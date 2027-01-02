"""A SIESTA vibration's run: its calls' own steps, and its result kept as its calls end.

MODULE  spectra.siesta_vibration (L2; numpy, the standard library and its
        siblings -- nothing that needs the package installed)
ROLE    the SIESTA route's steps (:func:`main`), and the run's plugin
        ``spectrum`` (:func:`add_calls`; `engines/vibration-siesta-run.md`
        § 8): read the run's force-constant call and the deck that ran it,
        each record through the reader that owns it, run the one analysis,
        and keep ``<label>.spectra.json`` and the optical calls' data file
        at the run's root
USED-BY each call's report steps (`mb_monitor.pyz point`), which run the
        kind's own steps in their place -- ``plan <deck>`` before SIESTA,
        ``record <deck> <output> --exit <rc>`` after it, ``pick <deck>``
        before each optical call (`execution/runs-of-points.md` § 1.2;
        `engines/vibration-siesta-run.md` § 3; `runfiles.VIBRATION_BUNDLE`);
        `run_plugins.raise_event`, which runs the plugin the kind table names
        -- in the job from that bundle, at launch and for `jobset
        consolidate` in molbuilder's own process; a
        call's runs (`call_parts`) for `spectra.vibration_points` (where a
        call goes on, the runs its steps are read across) and the call read
        whole (`read_force_constant_run`) for `spectra.displacement_sweep`
TRAVELS in ``mb_vibration.pyz`` (`runwrap.members`)

SIESTA takes no second derivative.  Its force-constant run nudges the free
atoms and writes ``<SystemLabel>.FC``; everything after that is the
harmonic analysis -- its modes from the one assembly both engines share
(`spectra.results.result_modes`), the rest of the result from the SIESTA
route's analysis (`spectra.vibrational_analysis`).  A vibration
calculation ends with its result on both engines (user, 2026-09-28), so the
SIESTA job runs that analysis itself, in its run, with the job's own
python, once its force constants are in hand; `jobset consolidate` runs the
same plugin in molbuilder's own process.

EVERY INPUT IS A RECORD THE CALL'S FOLDER HOLDS, and each is read by its
owner:

  * the deck (``SystemLabel``, the species, the FC range) -- the fdf
    reader, `parse.fdf`;
  * the deck's molbuilder blocks -- their one reader, `deck_record`:
    ``atom-metadata``'s order record (the deck's atoms in held-first order,
    the way back to the user order; none for a deck the sort left in the
    user order -- `model/atom-index.md` § 4.2, I5), ``engine-offset`` (the axis
    kinds, R3, and the box the run had, `engine_box_in`) and ``vibration`` (the
    stationarity criterion, the thermochemistry's temperature, the person's
    statement, the stage, Raman for and the Raman step -- its rule,
    ``step_rule``, and the zero-point fraction -- the molbuilder that prepared
    it, and of the structure the title, the identity columns and the notes);
  * the run's index -- its one reader, `runpoints.read_index`: how each
    call ended, and the `relax` call's relaxation record;
  * ``<label>.FC`` -- `parse.engines.siesta_fc`;
  * the run's output (FC step 0's geometry and forces, SIESTA's version) --
    SIESTA's one reading pass, `siesta_reader`;
  * the masses -- every atom's, as `prep` stated them in the ``vibration``
    block from `chemistry.atomic_mass` (I3): the analysis weights by them and
    the result states them.

WHICH ATOMS WERE NUDGED is the deck's ``FC.First``..``FC.Last`` -- the range
the run was told, which the ``.FC``'s own row count must agree with -- and
the held atoms are the rest: in the held-first copy (`engines/vibration.md`
§ 5.2) the free atoms are exactly that trailing range, and a deck that is
not so shaped is refused rather than read.

A FORCE-CONSTANT CALL CONTINUED OVER RUNS is read whole
(`engines/vibration-siesta-run.md` § 6): its runs are :func:`call_parts`'s,
each giving the whole atoms it finished, and :func:`read_force_constant_run`
joins them -- the range from the first run's ``FC.First``, each atom's force
constants and charges from the run that gave it, the reference from the first
run that gives an atom.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

# TWO WAYS, because this module travels beside the job (see the header).
try:                                        # inside molbuilder
    from ..atom_permutation import (AtomIndexMap, Permutation,
                                    map_rows_to_user_order,
                                    map_to_user_index)
    from ..parse.by_role import (MISMATCH, MISSING, READ, REFUSED, outcome_of,
                                 read_by_role)
    from ..parse.engines.siesta_grammar import (CHANNELS_BY_SPIN_COMPONENTS,
                                                CHARGE_PARTITIONS,
                                                FC_STEP_PATTERN, fc_step_count,
                                                fermi_levels)
    from ..constants import BOHR_ANGSTROM, HARTREE_BOHR_EV_ANGSTROM_ASE
    from ..parse.engines.siesta_fc import (ForceConstantFile,
                                           fc_block_asymmetry,
                                           hessian_from_fc, reference_frame_of)
    from ..parse.engines.siesta_frames import structure_of, trajectory_of
    from ..parse.types import ParseResult
    from ..parse.engines.siesta_reader import engine_version
    from ..parse.fdf import (GEOMETRY_KEYS, SPIN_COMPONENTS, deck_atoms,
                             fdf_key, parse_fdf_params, read_deck, read_fdf,
                             system_label)
    from ..units import UNIT_ON_A_PAGE
    from ..runfiles import compose
    from ..structure import Structure, order_record_in
    from ..parse.contract import (ending_stated, relaxation_judged_force,
                                  relaxation_of_output)
    from ..deck_record import (DeckRecordUnreadable, engine_box_in,
                               extract_atom_metadata,
                               extract_engine_offset,
                               extract_vibration_record)
    from ..engine_atom_index import convert_from_engine_numbering, siesta_numbering
    from ..identity import command_stage
    from ..sidecars.spectra import dump_spectra_json, stated_result
    from ..wrapper_log import log_of_run, read_wrapper_log, say
    from .methods import siesta_methods_text, with_siesta_raman_route
    from ..references import cited_keys
    from .results import (PHASE_COMPLETE, PHASE_EMPTY, PHASE_NOT_REQUESTED,
                          ROUTE_CHARGES, ROUTE_NONE, ROUTE_OPTICAL,
                          SpectraResults, modes_computed, modes_left_out,
                          none_on)
    from .vibrational_analysis import vibrational_analysis
    from .. import calcdirs
    from ..jobset.planned import Plan, bring
    from ..persist import sha256_of, write_bytes
    from .optical_data import read_optical_data, write_optical_data
    from ..runfiles import (CALCDIR_FILE, COORDINATES_FILE,
                            PSEUDO_FILE, ROLE_OPTICAL, ROLE_POINTS,
                            ROLE_SIESTA_OUT, ROLE_SPECTRA, SIESTA_EIG,
                            SIESTA_EPSIMG, SIESTA_FC, VIBRATION_BUNDLE,
                            RunNames, beside_the_deck, deck_role, files_in,
                            pseudo_package,
                            fixed_name, parse)
    from ..paths import run_folder_of
    from ..runrecord import (CONTINUED_FROM, RunRef, point_source,
                             read_continued_from, stamp,
                             write_continued_from)
    from .. import runpoints as _rp
    from ..run_plugins import ASKED, ENDED, reading_line
    from ..siesta.deck_lines import coordinates_text
    from ..siesta.vibration_phases import (FC, FC_FIRST, FC_LAST,
                                           FROM_STRUCTURE, OPTICAL, RELAX,
                                           Call, calls_of,
                                           force_constants_call,
                                           force_constants_in_hand,
                                           optical_calls, phase,
                                           planning_ran, point_entry,
                                           raman_for, side_states,
                                           stage_weights)
    from ..vibration import (RAMAN_STEP_FORCE_CONSTANT, displaced,
                             mode_over_atoms,
                             modes_the_step_could_not_take, raman_step_q,
                             raman_step_words)
except ImportError:                         # beside a job, in mb_vibration.pyz
    from by_role import (  # type: ignore[no-redef]
        MISMATCH, MISSING, READ, REFUSED, outcome_of, read_by_role)
    from siesta_grammar import (  # type: ignore[no-redef]
        CHANNELS_BY_SPIN_COMPONENTS, CHARGE_PARTITIONS, FC_STEP_PATTERN,
        fc_step_count, fermi_levels)
    from optical_data import (  # type: ignore[no-redef]
        read_optical_data, write_optical_data)
    from atom_permutation import (AtomIndexMap,  # type: ignore[no-redef]
                                  Permutation, map_rows_to_user_order,
                                  map_to_user_index)
    from constants import BOHR_ANGSTROM, HARTREE_BOHR_EV_ANGSTROM_ASE
    from siesta_fc import (ForceConstantFile, fc_block_asymmetry,
                           hessian_from_fc, reference_frame_of)
    from siesta_frames import structure_of, trajectory_of  # type: ignore[no-redef]
    from parse_types import ParseResult  # type: ignore[no-redef]
    from siesta_reader import engine_version
    from fdf import (GEOMETRY_KEYS,  # type: ignore[no-redef]
                     SPIN_COMPONENTS, deck_atoms, fdf_key, parse_fdf_params,
                     read_deck, read_fdf, system_label)
    from units import UNIT_ON_A_PAGE  # type: ignore[no-redef]
    from runfiles import compose
    from structure import Structure, order_record_in
    from contract import (ending_stated,  # type: ignore[no-redef]
                          relaxation_judged_force,
                          relaxation_of_output)
    from deck_record import (DeckRecordUnreadable, engine_box_in,
                             extract_atom_metadata,
                             extract_engine_offset, extract_vibration_record)
    from engine_atom_index import convert_from_engine_numbering, siesta_numbering
    from identity import command_stage  # type: ignore[no-redef]
    from spectra_sidecar import (  # type: ignore[no-redef]
        dump_spectra_json, stated_result)
    from wrapper_log import (log_of_run,  # type: ignore[no-redef]
                             read_wrapper_log, say)
    from methods import (  # type: ignore[no-redef]
        siesta_methods_text, with_siesta_raman_route)
    from references import cited_keys  # type: ignore[no-redef]
    from results import (PHASE_COMPLETE,  # type: ignore[no-redef]
                         PHASE_EMPTY, PHASE_NOT_REQUESTED, ROUTE_CHARGES,
                         ROUTE_NONE, ROUTE_OPTICAL, SpectraResults,
                         modes_computed, modes_left_out, none_on)
    from vibrational_analysis import vibrational_analysis
    import calcdirs
    from planned import Plan, bring
    from persist import sha256_of, write_bytes  # type: ignore[no-redef]
    from runfiles import (CALCDIR_FILE,  # type: ignore[no-redef]
                          COORDINATES_FILE,
                          PSEUDO_FILE, ROLE_OPTICAL, ROLE_POINTS,
                          ROLE_SIESTA_OUT, ROLE_SPECTRA, SIESTA_EIG,
                          SIESTA_EPSIMG, SIESTA_FC, VIBRATION_BUNDLE,
                          RunNames, beside_the_deck, deck_role,
                          files_in, fixed_name, parse,
                          pseudo_package)
    from paths import run_folder_of  # type: ignore[no-redef]
    from runrecord import (CONTINUED_FROM,  # type: ignore[no-redef]
                           RunRef, point_source, read_continued_from,
                           stamp, write_continued_from)
    import runpoints as _rp  # type: ignore[no-redef]
    from run_plugins import ASKED, ENDED, reading_line
    from deck_lines import coordinates_text
    from vibration_phases import (FC, FC_FIRST,  # type: ignore[no-redef]
                                  FC_LAST, FROM_STRUCTURE, OPTICAL, RELAX,
                                  Call, calls_of,
                                  force_constants_call,
                                  force_constants_in_hand, optical_calls,
                                  phase, planning_ran, point_entry,
                                  raman_for, side_states, stage_weights)
    from vibration import (  # type: ignore[no-redef]
        RAMAN_STEP_FORCE_CONSTANT, displaced, mode_over_atoms,
        modes_the_step_could_not_take, raman_step_q, raman_step_words)

#: A FORCE'S UNIT, as a page shows it (`units.UNIT_ON_A_PAGE`) -- every
#: force this route's words say.
_FORCE_UNIT = UNIT_ON_A_PAGE["eV/angstrom"]

#: What the result says about how the geometry was reached: the run it is
#: read from relaxes nothing (`engines/vibration.md` § 5.5).
GEOMETRY_NOTE = ("the force-constant run relaxes nothing: its reference "
                 "geometry is taken as the stationary point")


#: THE BLOCK'S KEYS EVERY READER OF IT ASKS: the planning of the optical
#: calls its ``raman``, the analysis its ``masses_amu`` -- a deck whose block
#: lacks one is refused by name (`engines/vibration-siesta-run.md` § 4).
VIBRATION_RECORD_ASKED = ("raman", "masses_amu")


def vibration_record(*, stage: str, force_criterion_ev_ang: Optional[float],
                     already_relaxed: bool,
                     force_criterion_from: str = "",
                     temperature_K: float,
                     masses_amu: Sequence[float],
                     molbuilder_version: str,
                     raman: Optional[Mapping[str, Any]] = None,
                     title: str = "",
                     identity: Optional[Mapping[str, Any]] = None,
                     info: Optional[Mapping[str, Any]] = None) -> dict:
    """The deck's ``vibration`` block, format v7 (`engines/vibration.md`
    § 5.3, `engines/vibration-siesta-run.md` § 4): what the run's steps read
    back and no SIESTA keyword states.  Built by `prep`, which holds every fact --
    the stage it prepares, the stage's resolved config (``relax_force_tol``,
    ``already_relaxed``), the thermochemistry's temperature, every atom's mass
    in the deck's order (``masses_amu``, `chemistry.atomic_mass`'s, I3), the
    molbuilder that renders the deck, **Raman for** and **the Raman step** as
    the optical phase applies them (``raman``: ``modes`` -- ``all`` or
    ``range`` -- and the range's two bounds; ``step_rule`` --
    ``force_constant_step`` or ``zero_point_fraction`` -- and the
    ``zero_point_fraction``, ``None`` under the first; ``None`` whole with
    Compute Raman off -- the two facts of that phase no keyword states), and
    what no other block of the deck carries of the structure -- its ``title``,
    its ``identity`` columns (`structure.IDENTITY_FIELDS`, in the deck's order)
    and its notes, ``info``, as prep hands them, the earlier run's records
    already left behind (the user, 2026-11-18: "Keep them, as PySCF does"), for
    the structure the result states (`engines/vibration.md` § 6.10, part 1) --
    and placed in the deck as given (`script_emit.emit_vibration_record`).  Its
    keys are read by :func:`result_of`.  The relaxation record is the `relax`
    call's, read from the run's index by the result writer
    (`engines/vibration-siesta-run.md` § 3), and its stage with it -- never the
    block's."""
    return {"stage": str(stage),
            "force_criterion_ev_ang": (None if force_criterion_ev_ang is None
                                       else float(force_criterion_ev_ang)),
            # where the tolerance came from -- said, never read
            "force_criterion_from": str(force_criterion_from),
            "already_relaxed": bool(already_relaxed),
            "temperature_K": float(temperature_K),
            "masses_amu": [float(m) for m in masses_amu],
            "molbuilder_version": str(molbuilder_version),
            "raman": (dict(raman) if raman is not None else None),
            "title": str(title or ""),
            "identity": {k: (list(v) if v is not None else None)
                         for k, v in (identity or {}).items()},
            "info": dict(info or {})}


class VibrationUnreadable(ValueError):
    """What a vibration's steps and its plugin cannot go on with -- the
    message names the file and what disagrees, ready for the session log;
    ``outcome`` the reading's (`parse.by_role.OUTCOMES`): an engine's file
    that did not read its own, anything else *refused*."""

    def __init__(self, words: str, outcome: str = REFUSED) -> None:
        super().__init__(words)
        self.outcome = outcome


def _engine_file(folder, names: "RunNames", role: str):
    """The data of the engine's file of ``role`` in ``folder``, through the
    one door (`parse.by_role.read_by_role`) -- or its reading's words and
    outcome, raised."""
    got = read_by_role(folder, names, role)
    if got.outcome != READ:
        raise VibrationUnreadable(got.words, got.outcome)
    return got.data


def _names_of(deck: Path, text: str) -> "RunNames":
    """The names of the stage whose deck ``deck`` is, read off its own
    (`runfiles.parse`) on the label its ``text`` states."""
    label = system_label(text)
    if not label:
        raise VibrationUnreadable(f"{deck.name} states no SystemLabel")
    rec = parse(deck.name, label)
    if rec is None or rec.stage is None:
        raise VibrationUnreadable(f"{deck.name} is not named on {label!r} with a "
                          f"stage (runfiles.compose)")
    return RunNames(label, rec.stage)


@dataclass(frozen=True)
class CallPart:
    """ONE RUN OF A FORCE-CONSTANT CALL, as the call is read
    (`engines/vibration-siesta-run.md` § 6): the call's folder in that run, its
    deck there, the atoms the run started and ended at (its ``FC.First`` and
    ``FC.Last``, SIESTA's numbering), the whole atoms it gives the call
    -- from ``first`` on -- its ``.FC`` read (``None`` where it wrote
    none), and its output (``None`` where it printed none) -- its deck and
    output named as that run's stage names them; ``gives_steps``, the steps
    of that output the call is read from, ``(start, stop)``: the reference
    from the first run that gives an atom, then each given atom's six
    movements -- ``None`` for a run that gives none; ``names``, that run's
    stage's.  The call's science
    (:func:`read_force_constant_run`) and the Results tab's frames of the
    runs before the one opened (`spectra.vibration_points`' ``parts_of``)
    read these, so the two share one reference and one set of steps."""
    folder: Path
    deck: Path
    first: int
    last: int
    atoms: int
    fc: Optional[ForceConstantFile]
    output: Optional[Path]
    gives_steps: Optional[Tuple[int, int]]
    names: "RunNames"

    @property
    def movements_after(self) -> int:
        """The movements its ``.FC`` holds past the atoms it gives -- of a
        call's last run, the stopped atom's finished movements, which run
        again."""
        return ((self.fc.n_blocks if self.fc is not None else 0)
                - len(FC_STEP_PATTERN) * self.atoms)


def call_parts(deck) -> Tuple[CallPart, ...]:
    """THE RUNS OF THE FORCE-CONSTANT CALL whose deck is ``deck``, in order
    (`engines/vibration-siesta-run.md` § 6): from the call's folder back -- a
    call taken over to the call it was taken from (its index entry's
    ``taken_from``, one hop), then each run's ``.continued-from`` while it
    reads *continued from* (`runrecord.point_source`), never past *started
    from*, the call's start in its first run.  Each gives its whole atoms from
    its ``FC.First``, up to the next run's ``FC.First`` or as far as its
    ``.FC`` holds whole atoms, whichever comes first; a run that finished no
    whole atom gives none.  A call one run computed is one part.  A folder no
    calculation holds is read alone.  Each run's files are read under the names
    its own stage gives them: a call taken over from another stage's run lies
    in it under this stage's names (`runfiles.RunNames.restaged`,
    `runs-of-points.md` § 1.2)."""
    deck = Path(deck).resolve()
    folder = deck.parent
    opened = _names_of(deck, read_deck(deck))
    base = calcdirs.where(folder).root
    chain = [folder]
    if base is not None:
        base = Path(base).resolve()
        taken = _rp.point_taken_from(base, folder)
        there = _rp.taken_from_folder(base, taken) if taken else None
        chain = [there.resolve() if there is not None else folder]
        while True:
            source = point_source(RunRef.at(base, chain[0]),
                                  read_continued_from(chain[0]), None)
            if source is None or source[0] != CONTINUED_FROM:
                break
            chain.insert(0, RunRef.read(source[1]).path(base).resolve())
    read = []
    for where in chain:
        stage = calcdirs.where(where).stage
        names = (RunNames(opened.label, stage) if stage is not None
                 else opened)
        here = where / names.restaged(deck.name, opened)
        if not here.is_file():
            raise VibrationUnreadable(f"no {here.name} in {where}: a run of the "
                              f"force-constant call is not there")
        scalars = read_fdf(read_deck(here))[0]
        try:
            first = int(scalars[fdf_key(FC_FIRST)][0])
            last = int(scalars[fdf_key(FC_LAST)][0])
        except (KeyError, IndexError, ValueError):
            raise VibrationUnreadable(f"{here.name} in {where} states no "
                              f"{FC_FIRST} / {FC_LAST}: it is not a "
                              f"force-constant deck") from None
        fc = read_by_role(where, names, SIESTA_FC)
        if fc.outcome not in (READ, MISSING):
            raise VibrationUnreadable(fc.words, fc.outcome)
        out = where / names.name(ROLE_SIESTA_OUT)
        read.append((where, here, first, last, fc.data,
                     out if out.is_file() else None, names))
    parts = []
    for i, (where, here, first, last, fc, output, names) in enumerate(read):
        atoms = fc.n_displaced if fc is not None else 0
        if i + 1 < len(read):
            atoms = max(0, min(atoms, read[i + 1][2] - first))
        # THE STEPS IT GIVES: the call's reference from the first run that
        # gives an atom, its own skipped in every later one.
        start = 1 if any(p.atoms for p in parts) else 0
        parts.append(CallPart(folder=where, deck=here, first=first,
                              last=last, atoms=atoms, fc=fc, output=output,
                              names=names,
                              gives_steps=((start, fc_step_count(atoms))
                                           if atoms else None)))
    return tuple(parts)


@dataclass(frozen=True)
class ForceConstantRun:
    """What a finished SIESTA force-constant call holds, every field read
    through the reader that owns it -- from the call's folder, or, of a call
    continued over runs, from its runs (:func:`call_parts`), its ``deck``
    the first run's.  Per-atom fields are in the deck's order -- the sorted
    copy's (`engines/vibration.md` § 5.2)."""
    deck: Path
    output: Path
    label: str
    #: the species label of each atom, and its atomic number
    elements: Tuple[str, ...]
    atomic_numbers: Tuple[int, ...]
    #: the species the deck defines, each label with its index
    #: (`parse.fdf.DeckAtoms.species`) -- read with the atoms, once: the
    #: species an optical call's coordinates name, and the pseudopotentials
    #: the result cites
    species: Tuple[Tuple[str, int], ...]
    #: FC step 0 -- the undisplaced geometry and the forces there
    positions_ang: np.ndarray
    reference_forces_ev_ang: np.ndarray
    #: 0-based, in range order: ``FC.First - 1`` .. ``FC.Last - 1`` -- of a
    #: call continued over runs, its first run's ``FC.First``
    displaced: Tuple[int, ...]
    cell: Optional[np.ndarray]
    axis_kind: Tuple[str, str, str]
    #: the deck's order record -- ``None`` for a deck in the user order
    permutation: Optional[Permutation]
    #: THE DECK'S STATEMENTS OF THE STRUCTURE but its atoms and its box
    #: (`engines/vibration.md` § 6.10, part 1): its ATOM-METADATA payload
    #: (the labels, the channels, the named rows, the order record), and
    #: from its `vibration` block what no block carries -- the title, the
    #: identity columns and the structure's notes (``info``).  The box is
    #: ``cell`` and ``axis_kind`` above, its ENGINE-OFFSET record read once.
    atom_metadata: Optional[dict]
    title: str
    identity: dict
    info: dict
    fc: ForceConstantFile
    engine_version: str
    #: the deck's ``vibration`` block (`script_emit.emit_vibration_record`)
    record: Mapping[str, Any]
    #: each step's partial charges as the run's output printed them -- one
    #: ``{partition: every atom's charge}`` per step, the deck's order,
    #: ``None`` for a step that printed none (`engines/vibration.md`
    #: § 5.10 ②)
    step_charges: Tuple[Optional[Mapping[str, Sequence[float]]], ...] = ()
    #: the partitions the deck asked for at every step -- its own
    #: ``Charge.*`` lines (`siesta_grammar.CHARGE_PARTITIONS`): none with
    #: Compute IR off.
    charges_asked: Tuple[str, ...] = ()

    @property
    def held(self) -> Tuple[int, ...]:
        """The atoms the run did not nudge -- the held set, in this order."""
        nudged = set(self.displaced)
        return tuple(i for i in range(len(self.elements)) if i not in nudged)


def read_force_constant_run(deck) -> ForceConstantRun:
    """Every input the run's analysis needs, read from the folder ``deck``
    sits in, its engine's files by their roles (:func:`_engine_file`) -- THE
    CALL WHOLE, its one
    reader for every reader of its force constants (`engines/vibration.md`
    § 5.5; `engines/vibration-siesta-run.md` § 6).  A call continued over runs
    is read from its parts (:func:`call_parts`): each run's force constants for
    the atoms it gives, and each of their movements' charges; the reference
    geometry and forces from the first run that gives an atom; the range the
    call's whole, from its first run's ``FC.First``, whose deck the result
    cites; the ``vibration`` block and the atoms from ``deck``, its last run's.
    Raises :class:`VibrationUnreadable` naming the file when a record is missing, two
    of them disagree, or the runs do not cover the free atoms."""
    deck = Path(deck)
    folder = deck.parent
    parts = call_parts(deck)
    # THE DECK WHOLE, its coordinates read from the file beside it
    # (`parse.fdf.read_deck`, `engines/vibration-siesta-run.md` § 4).
    text = read_deck(deck)
    names = _names_of(deck, text)
    scalars = read_fdf(text)[0]

    # THE ATOMS, as the deck wrote them -- the one reader (`parse.fdf`).
    try:
        atoms = deck_atoms(text)
    except ValueError as exc:
        raise VibrationUnreadable(f"{deck.name}: {exc}") from None
    if not atoms.labels:
        raise VibrationUnreadable(f"{deck.name} holds no atoms")
    atomic_numbers, elements = atoms.atomic_numbers, atoms.labels
    n = len(elements)

    # WHICH ATOMS WERE NUDGED: the range the call was told -- from its
    # first run's FC.First to its FC.Last, as its parts read them
    # (`engines/vibration-siesta-run.md` § 6).
    first, last = parts[0].first, parts[-1].last
    # SIESTA's atom numbers to the deck's 0-based positions, through the one
    # door for engine numbering (`model/atom-index.md` § 1); every check below
    # is on positions.
    lo, hi = convert_from_engine_numbering(first, "siesta"), convert_from_engine_numbering(last, "siesta")
    if not 0 <= lo <= hi < n:
        raise VibrationUnreadable(f"{deck.name}: {FC_FIRST} {first} .. {FC_LAST} "
                          f"{last} is not a range over its {n} atoms")
    displaced = tuple(range(lo, hi + 1))
    if displaced[-1] != n - 1:
        raise VibrationUnreadable(
            f"{deck.name}: the nudged atoms {FC_FIRST} {first} .. {FC_LAST} "
            f"{last} are not the trailing run of its {n} atoms, so the deck "
            f"was not written from the held-first copy")

    try:
        offset = extract_engine_offset(text)
        record = extract_vibration_record(text)
        atom_metadata = extract_atom_metadata(text)
        order = order_record_in(atom_metadata)
    except DeckRecordUnreadable as exc:
        raise VibrationUnreadable(f"{deck.name}: {exc}") from exc
    box = engine_box_in(offset)
    if box is None or len(box.axis_kind or ()) != 3:
        raise VibrationUnreadable(
            f"{deck.name} carries no engine-offset block, so nothing says "
            f"which axes repeat: prepare the stage again")
    if record is None:
        raise VibrationUnreadable(
            f"{deck.name} carries no vibration block -- the stationarity "
            f"criterion and the run's Raman for are not recorded: "
            f"prepare the stage again")
    lacking = [k for k in VIBRATION_RECORD_ASKED if k not in record]
    if lacking:
        raise VibrationUnreadable(
            f"{deck.name}'s vibration block states no {' and no '.join(lacking)}"
            f": prepare the stage again")
    # THE BOX THE RUN HAD -- the record's one read the structure the result
    # states is built with (`deck_record.engine_box_in`, the ENGINE-OFFSET
    # block), never a second read of the deck's lattice.
    cell = box.cell

    # THE RUN'S OWN ACCOUNT: FC step 0, and the version SIESTA states.
    reading = _engine_file(folder, names, ROLE_SIESTA_OUT)
    output = folder / names.name(ROLE_SIESTA_OUT)
    if len(parts) == 1:
        # ONE RUN COMPUTED IT -- taken over or not -- read where it is
        # opened.
        fc = _engine_file(folder, names, SIESTA_FC)
        reference_reading, reference_name = reading, output.name
        step_charges = tuple(s.get("charges") for s in reading["steps"])
        cited = deck
    else:
        fc, reference_reading, reference_name, step_charges = _joined(
            parts, names.name(SIESTA_FC), len(displaced))
        cited = parts[0].deck
    step = reference_frame_of(reference_reading, name=reference_name)
    reference = structure_of(step["coords"])
    said = tuple(reference.elements)
    if said != elements:
        raise VibrationUnreadable(
            f"{reference_name} describes {len(said)} atoms in an order that "
            f"is not {deck.name}'s: the run and the deck disagree about the "
            f"atoms")
    return ForceConstantRun(
        deck=cited, output=output, label=names.label,
        elements=elements, atomic_numbers=atomic_numbers,
        species=atoms.species,
        positions_ang=reference.positions,
        reference_forces_ev_ang=np.asarray(step["forces"], dtype=float),
        displaced=displaced,
        cell=(np.asarray(cell, dtype=float) if cell is not None else None),
        axis_kind=tuple(box.axis_kind),
        permutation=order,
        atom_metadata=atom_metadata,
        title=str(record.get("title") or ""),
        identity=dict(record.get("identity") or {}),
        info=dict(record.get("info") or {}),
        fc=fc,
        engine_version=engine_version(reading.get("runtime_info")) or "",
        record=record,
        step_charges=step_charges,
        # WHAT THE DECK ASKED, from its own lines -- the one statement of
        # it (`engines/vibration.md` § 5.3).
        charges_asked=tuple(p.name for p in CHARGE_PARTITIONS
                            if (scalars.get(fdf_key(p.keyword))
                                or [None])[0] == p.value))


def _joined(parts: Sequence[CallPart], fc_name: str, n_free: int):
    """A CALL CONTINUED OVER RUNS, joined (`engines/vibration-siesta-run.md`
    § 6): ``(fc, reference reading, its output's name, step charges)`` -- the
    force constants of the atoms each run gives, in the call's order, as one
    table named as its last run's ``.FC``; the reading of the first run that
    gives an atom, whose step 0 is the call's reference; and the steps'
    charges, that reference's, then each given atom's six movements' from the
    run that gave it, each run's own output read (:attr:`CallPart.output`).
    Refused where the runs do not cover the ``n_free`` free atoms, or their
    ``.FC`` files disagree on the atoms or the displacement."""
    giving = [p for p in parts if p.atoms]
    held = sum(p.atoms for p in parts)
    if held != n_free or not giving:
        raise VibrationUnreadable(
            f"the force-constant call's runs hold {held} of its {n_free} free "
            f"atoms whole: " + ", ".join(f"{p.folder.parent.name}/"
                                         f"{p.folder.name} {p.atoms}"
                                         for p in parts))
    first = giving[0].fc
    for p in giving[1:]:
        if (p.fc.n_atoms, p.fc.displacement_ang) != (
                first.n_atoms, first.displacement_ang):
            raise VibrationUnreadable(
                f"{fc_name} in {p.folder} states {p.fc.n_atoms} atoms "
                f"nudged by {p.fc.displacement_ang} Å, and in "
                f"{giving[0].folder} {first.n_atoms} by "
                f"{first.displacement_ang} Å: the runs are not one "
                f"calculation")
    charges: list = []
    reference_reading = None
    for p in giving:
        reading = _engine_file(p.folder, p.names, ROLE_SIESTA_OUT)
        if reference_reading is None:
            reference_reading = reading
        start, stop = p.gives_steps
        charges += [s.get("charges") for s in reading["steps"][start:stop]]
    k = np.concatenate([p.fc.k[:p.atoms] for p in giving])
    fc = ForceConstantFile(path=str(parts[-1].folder / fc_name),
                           n_atoms=first.n_atoms,
                           displacement_ang=first.displacement_ang,
                           n_displaced=n_free, k=k,
                           n_blocks=len(FC_STEP_PATTERN) * n_free)
    return fc, reference_reading, giving[0].names.name(ROLE_SIESTA_OUT), tuple(charges)


def equilibrium_structure(run: ForceConstantRun) -> dict:
    """THE STRUCTURE THE RESULT STATES, whole and in the user order
    (`engines/vibration.md` § 6.10, part 1): the force-constant reference
    geometry with the box the run had (``Structure.in_engine_box``, the run
    door's rule), the deck's labels, channels, rows and order record applied
    through the structure's one door (``Structure.apply_atom_metadata``),
    the title, the identity columns and the notes from the `vibration`
    block, then put back in the user order (``Structure.restored``).  **Checked**: the
    atoms the run did not nudge are the structure's held set, both held labels
    (``Structure.held_atoms``) -- a deck whose two statements of the
    held set disagree is refused."""
    struct = Structure(
        elements=list(run.elements),
        positions=np.array(run.positions_ang, dtype=float),
        title=run.title,
        info=dict(run.info),
        **{k: (list(v) if v is not None else None)
           for k, v in run.identity.items()})
    if run.cell is not None:
        struct = struct.in_engine_box(run.cell, run.axis_kind)
    struct.apply_atom_metadata(run.atom_metadata or {})
    held_label = struct.held_atoms(for_spectrum=True)
    if held_label != sorted(run.held):
        raise VibrationUnreadable(
            f"{run.deck.name} states two held sets: its labels hold "
            f"{struct.atoms_named(held_label) or 'no atom'}, and its "
            f"{FC_FIRST} .. {FC_LAST} leaves {struct.atoms_named(run.held) or 'no atom'} "
            f"unnudged")
    return struct.restored().to_dict(view=False)


def partial_charges_of(run: ForceConstantRun) -> Optional[dict]:
    """THE FORCE-CONSTANT RUN'S CHARGES, as the result states them
    (`engines/vibration.md` § 5.10 ②, § 6.2): every atom's charge at every
    step, by partition, in the user order, beside each step's displaced
    atom (its user index), axis and side -- the steps SIESTA's own order
    (§ 5.4: the reference, then each nudged atom along x, y, z, side -1
    before +1).  ``None`` when the deck asked for none -- Compute IR off
    (``charges_asked``).  A partition asked that the output prints at no
    step, or at some steps and not at every one, is refused: the run and
    its charges disagree."""
    if not run.charges_asked:
        return None
    printed = {p for s in run.step_charges if s for p in s}
    missing = [p for p in run.charges_asked if p not in printed]
    if missing:
        raise VibrationUnreadable(
            f"{run.deck.name} asks for the {' and '.join(missing)} charges at "
            f"every step (Compute IR) and {run.output.name} prints none: the "
            f"run and its deck disagree")
    n = len(run.elements)
    expected = fc_step_count(len(run.displaced))
    if len(run.step_charges) != expected:
        raise VibrationUnreadable(
            f"{run.output.name} reads {len(run.step_charges)} steps; the "
            f"force-constant run over {len(run.displaced)} free atom(s) "
            f"takes {expected}")
    every_atom = list(range(n))
    charges = {}
    for p in run.charges_asked:
        rows = []
        for i, s in enumerate(run.step_charges):
            row = (s or {}).get(p)
            if row is None or len(row) != n:
                raise VibrationUnreadable(
                    f"{run.output.name}: step {i} prints no {p} charges for "
                    f"its {n} atoms, which other steps print -- the run and "
                    f"its charges disagree")
            rows.append([float(q) for q in map_rows_to_user_order(
                run.permutation, row, every_atom, n)[0]])
        charges[p] = rows
    steps = [{"atom": None, "axis": None, "side": 0}]
    for k in run.displaced:
        user = map_to_user_index(run.permutation, [k], n)[0]
        for axis, side in FC_STEP_PATTERN:
            steps.append({"atom": int(user), "axis": axis, "side": side})
    return {"displacement_ang": float(run.fc.displacement_ang),
            "steps": steps, "charges_e": charges}


def result_of(run: ForceConstantRun,
              relaxation: Optional[Mapping[str, Any]] = None,
              relaxation_stage: Optional[str] = None) -> SpectraResults:
    """The run's result: its block, masses and geometry through the one
    analysis (`spectra.vibrational_analysis`), with what this route says of
    itself -- the Methods paragraph, the force-constant facts, the stage.
    ``relaxation`` is the run's `relax` call's record, from the run's index
    (`engines/vibration-siesta-run.md` § 3), which the result's `relaxation`
    block carries whole; ``None`` when the structure was stated relaxed.
    ``relaxation_stage`` the stage whose run computed it, where not this one: a
    displacement sweep's later stage took it over from its first (§ 5.9)."""
    n = len(run.elements)
    if run.fc.n_atoms != n:
        raise VibrationUnreadable(f"{Path(run.fc.path).name} describes "
                          f"{run.fc.n_atoms} atoms; {run.deck.name} has {n}")
    H = hessian_from_fc(run.fc, run.displaced)
    rec = dict(run.record)
    if relaxation is not None:
        rec["relaxation"] = dict(relaxation)
        # THE STAGE WHOSE RUN RELAXED -- this one's `relax` call
        # (`engines/vibration-siesta-run.md` § 1), or the stage it was taken
        # over from (§ 5.9): the remedy's launch line names it.
        rec["relaxation_stage"] = relaxation_stage or rec.get("stage")
    criterion = rec.get("force_criterion_ev_ang")
    if (relaxation_stage and relaxation_stage != rec.get("stage")
            and (relaxation or {}).get("force_tolerance_ev_ang") is not None):
        # THE FORCE THE GEOMETRY WAS RELAXED TO -- the tolerance of the stage
        # it was taken over from, which its record carries (§ 5.5, § 5.9).
        criterion = float(relaxation["force_tolerance_ev_ang"])
    # THE MASSES, as `prep` stated them (I3) -- one per atom of the deck.
    masses = rec["masses_amu"]
    if len(masses) != n:
        raise VibrationUnreadable(
            f"{run.deck.name}'s vibration block states {len(masses)} masses "
            f"for its {n} atoms")
    res = vibrational_analysis(
        H, [float(m) for m in masses],
        run.positions_ang, run.elements, run.held,
        axis_kind=run.axis_kind, cell=run.cell, permutation=run.permutation,
        structure=equilibrium_structure(run),
        engine="siesta", engine_version=run.engine_version,
        molbuilder_version=str(rec.get("molbuilder_version") or ""),
        geometry_note=GEOMETRY_NOTE,
        reference_forces_ev_ang=run.reference_forces_ev_ang,
        force_criterion_ev_ang=criterion,
        already_relaxed=bool(rec.get("already_relaxed")),
        relaxation=rec.get("relaxation"),
        relaxation_stage=rec.get("relaxation_stage"),
        temperature_K=float(rec["temperature_K"]),
        config={"engine": "siesta", "calculation": "vibration",
                "stage": rec.get("stage"),
                # HOW IT WAS COMPUTED -- the functional, the basis, the mesh
                # -- as the force-constant deck states it (§ 6.2).
                "deck": _deck_cited(run.deck, run.species)},
        engine_metadata={
            "fc_file": Path(run.fc.path).name,
            "fc_displacement_ang": run.fc.displacement_ang,
            # SIESTA'S NUMBERING -- the deck's held-first order, 1-based:
            # an engine fact, not an atom's identity (`model/atom-index.md`
            # § 4).
            "fc_range_engine_1based": [siesta_numbering(run.displaced[0]),
                                siesta_numbering(run.displaced[-1])],
            # The block's own numerics, before the symmetrisation hides them
            # (`engines/vibration.md` § 5.5).
            "fc_asymmetry_max_ev_ang2": fc_block_asymmetry(run.fc,
                                                           run.displaced),
            "reference_force_criterion_ev_ang": (
                None if criterion is None else float(criterion))})
    # THE METHODS PARAGRAPH, once the analysis has said how many motions it
    # removed -- its own count, not a second derivation of it (R1).
    charges = partial_charges_of(run)
    methods = siesta_methods_text(
        displacement_bohr=run.fc.displacement_ang / BOHR_ANGSTROM,
        n_free=len(run.displaced), n_held=len(run.held),
        n_rigid=int(res.removed_motions["count"]),
        engine_version=run.engine_version,
        charge_partitions=tuple(charges["charges_e"]) if charges else ())
    # THE INFRARED IS THE CHARGES', derived on request from them -- done
    # once they are stored (`engines/vibration-siesta-run.md` § 8).
    return replace(res, methods_text=methods,
                   bibliography_keys=cited_keys(methods),
                   partial_charges=charges,
                   phase_ir=(PHASE_COMPLETE if charges
                             else PHASE_NOT_REQUESTED),
                   ir_route=ROUTE_CHARGES if charges else ROUTE_NONE)


#: A CALL THAT HAS RUN -- done or failed -- OR WAS LEFT OUT BY THE PICK, by
#: its row's state (`runpoints.rows_of`'s, `continuation.point_rows`'s):
#: what the Raman phase is *complete* by once every optical call is one
#: (`engines/vibration-siesta-run.md` § 8).  A call *queued*, *running* or
#: *not run* is none of them.
_RAN_OR_LEFT_OUT = ("finished", "failed", _rp.LEFT_OUT)


def _with_raman_phase(res, run, optical, rows, planned: bool):
    """``res`` with its Raman phase BY THE ONE RULE
    (`engines/vibration-siesta-run.md` § 8) -- the optical calls' citation
    ``optical`` (``None`` where the run planned none), each call's state by
    its row in ``rows`` (`siesta.vibration_phases.side_states`), and
    whether the planning has run, ``planned``
    (`siesta.vibration_phases.planning_ran`): with Compute Raman off (the
    deck's `vibration` block's ``raman`` null), *not requested*; before the
    planning, *empty*, the route none, the Methods sentence saying Raman was
    asked and its calls are not planned yet; once it ran, with no call kept
    -- every one left out, no mode on, or a range that kept no mode -- the
    route none and *complete*; else the route optical, *complete* once
    every optical call has run or was left out, each by its row's state
    (:data:`_RAN_OR_LEFT_OUT`), else *empty*.  The step of the difference
    where one serves every mode (``delta`` under the force-constant
    displacement, none under the zero-point fraction), and the Methods
    paragraph's sentence for the route, naming the modes computed the step
    could not take and the modes left out."""
    raman = run.record.get("raman")
    states = side_states(rows)
    unplanned = raman is not None and not planned
    nothing = (not unplanned and optical is not None
               and none_on(optical, states))
    route = (ROUTE_OPTICAL if optical is not None and not unplanned
             and not nothing else ROUTE_NONE)
    ran = all(r.get("state") in _RAN_OR_LEFT_OUT
              for r in rows if r.get("phase") == OPTICAL)
    # ...THE STEP AS TAKEN, the modes computed its rule could not take
    # named, each only once both its sides have run (`modes_computed`'s
    # `kept`); the modes left out named.
    methods = with_siesta_raman_route(
        res.methods_text, route, raman,
        imaginary_modes=(modes_the_step_could_not_take(
            optical, res.modes, modes_computed(optical, states, kept=True))
            if route == ROUTE_OPTICAL else ()),
        left_out=(modes_left_out(optical, states)
                  if route == ROUTE_OPTICAL else ()),
        none_on=nothing, unplanned=unplanned)
    return replace(
        res, optical=optical, raman_route=route,
        phase_raman=(PHASE_NOT_REQUESTED if raman is None
                     else PHASE_EMPTY if unplanned
                     else PHASE_EMPTY if route == ROUTE_OPTICAL and not ran
                     else PHASE_COMPLETE),
        # THE STEP OF THE DIFFERENCE where one serves every mode: the
        # force-constant displacement's; under a fraction of each mode's
        # zero-point amplitude each mode's is its own δQ, in `optical`.
        raman_fd_step_ang=(float(run.fc.displacement_ang)
                           if route == ROUTE_OPTICAL
                           and optical["step"]["rule"]
                           == RAMAN_STEP_FORCE_CONSTANT else None),
        methods_text=methods,
        bibliography_keys=cited_keys(methods))


# --------------------------------------------------------------------- #
#  A run of points: the kind's own steps of each call, run by its report #
#  steps (`execution/runs-of-points.md` § 1.2;                          #
#  `engines/vibration-siesta-run.md` § 3)                               #
# --------------------------------------------------------------------- #

@dataclass(frozen=True)
class _RunHere:
    """The run a step writes in: its folder and the calculation's root
    (`calcdirs.where`), the stage's names, and the name of the deck every
    call of the run is run from (`runfiles.deck_role`) -- the run's index
    path and places composed from them."""
    run_dir: Path
    root: Path
    label: str
    names: "RunNames"
    deck_name: str

    @property
    def index(self) -> Path:
        return _rp.index_path(self.run_dir, self.names)

    @property
    def place(self) -> "calcdirs.RunPlace":
        """The run's places, composed by the one door
        (`calcdirs.RunPlace`, `runs-of-points.md` § 2.4)."""
        return calcdirs.RunPlace.of(self.run_dir)


@dataclass(frozen=True)
class _CallHere(_RunHere):
    """The call a step runs in: its run's (:class:`_RunHere`), its folder
    and deck, and the call's folder below the run -- its entry's key -- as
    the folder door answers it (`calcdirs.where`)."""
    folder: Path = Path()
    deck: Path = Path()
    rel: str = ""


def _here(deck) -> _CallHere:
    """Where this step runs, read off the call's folder and its deck's
    name (`calcdirs.where`; `runfiles.parse`): the run's folder above it,
    the calculation's root, and the stage's names."""
    deck = Path(deck).resolve()
    folder = deck.parent
    names = _names_of(deck, read_deck(deck))
    w = calcdirs.where(folder)
    if w.run_folder is None or w.root is None:
        raise VibrationUnreadable(f"{folder} is no call of a run: its place record "
                          f"names no run above it ({CALCDIR_FILE})")
    return _CallHere(run_dir=Path(w.run_folder).resolve(),
                     root=Path(w.root).resolve(), label=names.label,
                     names=names, deck_name=deck.name,
                     folder=folder, deck=deck, rel=str(w.point))


def _run_here(run_dir) -> _RunHere:
    """The run at ``run_dir``, read off its folder alone -- the part that
    travels opens no calculation (`execution/architecture.md` § 3.3): its
    place (`calcdirs.where`), and the stage's names by its index, named on
    the calculation's label (`runfiles.ROLE_POINTS`,
    ``<label>_<NN>_<stage>.points.json``).  Refused by name where the
    folder is no run of points, or holds no index -- a run launch has not
    filled."""
    run_dir = Path(run_dir).resolve()
    w = calcdirs.where(run_dir)
    if not w.of_points or w.root is None or w.stage is None:
        raise VibrationUnreadable(f"{run_dir} is no run of points: its place record "
                          f"names none ({CALCDIR_FILE})")
    found = _rp.index_in(run_dir)
    names = (RunNames.of_file(found.name, ROLE_POINTS, w.stage)
             if found is not None else None)
    if names is None:
        raise VibrationUnreadable(
            f"{run_dir} holds no index of its calls "
            f"(*_{w.stage}{ROLE_POINTS}): launch writes it as it fills the "
            f"run")
    return _RunHere(run_dir=run_dir, root=Path(w.root).resolve(),
                    label=names.label, names=names,
                    deck_name=names.name(deck_role("siesta")))


def add_calls(run, event: str, point: Optional[str] = None, *,
              handed: Optional[Mapping[str, Any]] = None) -> list:
    """THE RUN'S PLUGIN ``spectrum`` (the kind table's;
    `execution/monitor-plugins.md` § 3, § 4; `engines/vibration-siesta-run.md`
    § 8): what the run at ``run`` holds and its records do not, added to them
    -- nothing before its force constants are in hand
    (`siesta.vibration_phases.force_constants_in_hand`).

    THE OPTICAL CALLS' DATA FILE takes the calls that ended since it was
    written; the rest of it is copied.  THE RESULT, its modes and its
    infrared's source, is written where there is none, where it cites no
    data file though calls are planned, and at the run's end; ``asked`` makes
    both from the run's own files, whatever is there.

    ``handed`` the run's calls as whoever raised the event read them
    (``rows``), else the index's (`runpoints.rows_of`).  Answers the summary's
    lines: the outcome of each call read, and the force constants' where they
    did not read."""
    here = _run_here(run)
    index = _rp.read_index(here.index)
    rows = list((handed or {}).get("rows")
                or _rp.rows_of(index, here.run_dir))
    if not force_constants_in_hand(rows):
        return []
    lines: list = []
    result = here.run_dir / here.names.name(ROLE_SPECTRA)
    data = here.run_dir / here.names.name(ROLE_OPTICAL)
    calls = [c for c in calls_of(index) if c.phase == OPTICAL]
    held = (read_optical_data(data)
            if event != ASKED and data.is_file() else None)
    write = (event in (ASKED, ENDED) or not result.is_file()
             or (bool(calls) and stated_result(result).get("optical") is None))
    got = None
    if write or (calls and held is None):
        fc = Call(FC, FC).rel
        try:
            got = _force_constants(here, index, rows)
            lines.append(reading_line(READ, fc))
        except VibrationUnreadable as exc:
            lines.append(reading_line(exc.outcome, fc, str(exc)))
        except Exception as exc:                        # noqa: BLE001
            outcome, words = outcome_of(exc)
            lines.append(reading_line(outcome, fc, words))
    if calls and (held is not None or got is not None):
        payload, added, said = _optical_payload(
            here, index, calls, rows, held=held,
            res=got[1] if got is not None else None)
        lines += said
        if added or held is None:
            write_optical_data(payload, data)
    if got is not None:
        run_read, res = got
        dump_spectra_json(_with_raman_phase(
            res, run_read, _citation(payload, data) if calls else None, rows,
            planning_ran(rows, index.get("facts"))), result)
    return lines


def _call_of(here: _CallHere, index: dict) -> "Call":
    """The call this folder is, as the run's index lists it -- refused by
    name where it lists none."""
    entry = _rp.entry_of(index, here.rel)
    if entry is None:
        raise VibrationUnreadable(f"the run's index lists no call {here.rel!r}")
    return Call.from_entry(entry)


def _facts(index: dict, call: "Call") -> dict:
    """What the run's index keeps of ``call`` beyond what it is."""
    return (_rp.entry_of(index, call.rel) or {}).get("facts") or {}


def plan_call(deck) -> None:
    """THE PLAN STEP of one call, before its engine -- the vibration's own
    step ``before`` (`execution/runs-of-points.md` § 1.2;
    `engines/vibration-siesta-run.md` § 3): the call's coordinates where they
    are another call's result -- the force constants' from the `relax` call's
    output, written as its `coordinates.fdf` -- and what its index entry keeps
    of it: its deck's and coordinates' sha256, where they came from, its seed.
    Its start and the run's `start` are its report step's."""
    here = _here(deck)
    index = _rp.read_index(here.index)
    call = _call_of(here, index)
    rule = phase(call.phase)
    coords = here.folder / COORDINATES_FILE
    came_from = "the structure, as prep wrote it"
    # A CALL CONTINUED from its own last run's warm files -- the hand-over
    # launch makes of a call whose relaunch is `continue`, its record
    # reading *continued from* (`runrecord.point_source`;
    # `engines/vibration-siesta-run.md` § 6), never a call *started from* one
    # of its own run's: the run it continues, said -- its geometry its own last
    # where it starts from the structure (the relaxation's); a force-constant
    # call's is its reference, as below, its deck reading no geometry it saved
    # (§ 5.3).
    started = (read_continued_from(here.folder)
               if rule.relaunch == _rp.CONTINUE else None)
    relation = (point_source(RunRef.at(here.root, here.folder), started,
                             None) if started is not None else None)
    continued = (relation[1] if relation is not None
                 and relation[0] == CONTINUED_FROM else None)
    if continued is not None and rule.coordinates == FROM_STRUCTURE:
        came_from = f"its own last geometry, continued from {continued}"
    # ITS COORDINATES, where its phase's row says they come from
    # (`PhaseRule.coordinates`): planned by the step of the call that plans
    # it, or that call's last geometry step, where the run walks it.
    source = rule.coordinates
    if rule.planned:
        came_from = str(_facts(index, call).get("coordinates_from") or
                        f"planned by the {source} call's record step")
    elif source in {c.phase for c in calls_of(index)}:
        source_dir = here.place.point(Call(source, source).rel)
        out = source_dir / here.names.name(ROLE_SIESTA_OUT)
        reading = _engine_file(source_dir, here.names, ROLE_SIESTA_OUT)
        steps = reading.get("steps") or []
        last = next((s for s in reversed(steps) if s.get("coords")), None)
        if last is None:
            raise VibrationUnreadable(f"{out.name} holds no geometry step")
        text = read_deck(here.deck)
        taken = structure_of(last["coords"])
        write_bytes(coords, coordinates_text(taken.elements,
                                             taken.positions.tolist(),
                                             dict(deck_atoms(text).species)
                                             ).encode("utf-8"))
        came_from = f"{source}/{out.name}, its last geometry step"
    if not coords.is_file():
        raise VibrationUnreadable(f"{coords.name} is not beside {here.deck.name}: "
                          f"the call has no coordinates to compute at")
    seed = (here.folder / compose(here.label, rule.seed[1])
            if rule.seed is not None else None)
    seeded = seed is not None and seed.is_file()
    _rp.note(index, call.rel,
             deck_sha256=sha256_of(here.deck),
             coordinates_sha256=sha256_of(coords),
             coordinates_from=came_from,
             seed=(seed.name if seeded else None),
             seed_from=(f"its own warm files, from {continued}"
                        if continued is not None
                        else f"{rule.seed[0]}, copied by the walk" if seeded
                        else None))
    _rp.write_index(here.index, index)
    say("INFO", f"vibration: {call.words()} planned -- coordinates from "
        f"{came_from}")


def _relaxation_record(output: Path, here: "_CallHere") -> Optional[dict]:
    """The `relax` call's record -- the one record function
    (`parse.contract.relaxation_of_output`, `model/parse.md` § 5b.1) over
    SIESTA's one reading pass: each step a frame, its structure, its
    forces and the engine's own Max lines, made the parser's trajectory by
    its own conversion (`siesta_frames.trajectory_of`), so this record and
    the one a viewer makes of the same output count the same steps;
    ``None`` for a run that relaxed nothing.  Written beside the engine,
    which does not know the projects tree, it names the output from the
    calculation's folder, the call's folder spelled as a run of this
    calculation is (`runrecord.RunRef`, `job-system.md` § 5.4) --
    *02_freq/run-0/relax/CO2_02_freq.out*."""
    output = Path(output)
    return relaxation_of_output(
        output,
        trajectory_of(_engine_file(here.folder, here.names,
                                   ROLE_SIESTA_OUT),
                      envelope=ParseResult.envelope("siesta", output),
                      source_format="siesta"),
        source=f"{RunRef.at(here.root, here.folder)}/{output.name}",
        engine="siesta")


def _relaxation_outcome(record: Optional[Mapping[str, Any]],
                        continued: Optional[str] = None) -> Optional[str]:
    """THE RELAXATION'S OUTCOME, as its milestone says it (`run-reports.md`
    § 2.9): whether it converged, in how many moves, and the largest force
    on the free atoms against its tolerance -- its record's own facts;
    ``None`` for a run that relaxed nothing.  The record is of the call's
    output, so a relaxation ``continued`` from an earlier run's geometry
    counts the moves since -- said."""
    if not record:
        return None
    n = int(record["n_steps"])
    force = relaxation_judged_force(record)
    said = "converged" if record["converged"] else "did not converge"
    since = f" continuing {continued}" if continued else ""
    return (f"the relaxation {said} in {n} move{'' if n == 1 else 's'}"
            f"{since}: the largest force "
            f"on the free atoms {float(force):.4g} {_FORCE_UNIT} "
            f"(tol {float(record['force_tolerance_ev_ang']):g})")


def _reference_force_words(res: SpectraResults) -> Optional[str]:
    """THE VERDICT ON THE REFERENCE GEOMETRY in words -- the one sentence
    the force constants' milestone says it in (`engines/vibration.md`
    § 5.5, `run-reports.md` § 2.9): the largest
    force on the free atoms there, against the tolerance the result's
    verdict was taken against (``reference_force_criterion_ev_ang``, the
    result's own), and whether that makes it a stationary point -- the
    result's `relaxation` block's facts; ``None`` where it states no such
    force."""
    stationary = res.relaxation or {}
    f_eh = stationary.get("max_force_eh_bohr")
    if f_eh is None:
        return None
    tol = res.engine_metadata.get("reference_force_criterion_ev_ang")
    verdict = {True: "a stationary point",
               False: "not a stationary point"}.get(stationary.get("converged"))
    return (f"at the reference geometry the largest force on the free "
            f"atoms {f_eh * HARTREE_BOHR_EV_ANGSTROM_ASE:.4g} {_FORCE_UNIT}"
            + (f" (tol {float(tol):g})" if tol is not None else "")
            + (f" -- {verdict} at this level of theory" if verdict else ""))


def _force_constants_outcome(res: SpectraResults, planned: int) -> str:
    """THE FORCE CONSTANTS' OUTCOME, as their milestone says it
    (`run-reports.md` § 2.9): how many modes, and how many imaginary; the
    largest force on the free atoms at the reference geometry against the
    tolerance, and whether that makes it a stationary point -- the result's
    own verdict (its `relaxation` block, `engines/vibration.md` § 2.2); and
    the optical calls planned."""
    imag = sum(bool(m.has_imag) for m in res.modes)
    bits = [f"the force constants: {len(res.modes)} modes, "
            + (f"{imag} imaginary" if imag else "none imaginary")]
    verdict = _reference_force_words(res)
    if verdict is not None:
        bits.append(verdict)
    if planned:
        bits.append(f"{planned} optical call{'' if planned == 1 else 's'} "
                    f"planned")
    return "; ".join(bits)


def _plan_optical(here: _CallHere, run: ForceConstantRun, res: SpectraResults,
                  index: dict) -> int:
    """THE OPTICAL CALLS PLANNED once the force constants are known
    (`engines/vibration-siesta-run.md` § 3; `engines/vibration-raman.md` § 3):
    the equilibrium and both calls of EVERY MODE, so the stage's weights can
    turn any mode on while the run goes -- they choose which run, by the pick
    (`runs-of-points.md` § 1.2, *The kind's pick*) -- each mode's ``δQ`` by the
    deck's `vibration` block's Raman step (`vibration.raman_step_q`: ``δ /
    max_k |L_k|``, ``δ`` the `.FC` header's displacement, or ``f Q_zp``, an
    imaginary mode taking the first) -- and for each frame a call folder below
    the run's `optical/`, opened through the opener's travelling core
    (`calcdirs.record`, `planned.bring` from :func:`_optical_source` -- the
    run's own copy of the optical phase's files, which the opener put in its
    `optical/` container), holding what is its own (*What a planned point's
    folder holds*), its `coordinates.fdf` (``R₀ ± δQ·L``, the one displacement
    rule, `vibration.displaced`) and its index entry.  Returns how many were
    planned -- 0 with Compute Raman off, the stage running no optical phase."""
    raman = run.record["raman"]
    if raman is None:
        return 0
    step = {"rule": str(raman["step_rule"]),
            "zero_point_fraction": raman.get("zero_point_fraction")}
    files_from = _optical_source(here)
    planned = list(range(1, len(res.modes) + 1))
    delta = float(run.fc.displacement_ang)
    # THE SELECTION, AS ASKED AND AS PLANNED (`engines/vibration-siesta-run.md`
    # § 7; `engines/vibration-raman.md` § 3): *Raman for* as asked -- what a
    # mode with no line in the stage's `raman-order` weighs by -- and the modes
    # planned, every one.  `asked` is *Raman for* alone (`model/datafiles.md`
    # § 9.3) -- the step is stated once, as `step`, beside it.
    index.setdefault("facts", {})["selection"] = {
        "asked": raman_for({"vibration": {"raman": raman}}),
        "applied": planned, "delta_ang": delta,
        "step": step}
    if not planned:
        return 0
    n = len(run.elements)
    r0 = np.asarray(run.positions_ang, dtype=float)
    # THE MODE OVER EVERY ATOM, in the deck's order: the result lists it by
    # user index (`model/atom-index.md` § 5), the deck by the engine's.
    order = (run.permutation.map_to_user_index(list(range(n)))
             if run.permutation is not None else list(range(n)))
    species = dict(run.species)
    pushed = []          # each mode, its frequency, δQ and vector
    forced = []          # the modes the step's rule could not take
    for k in planned:
        m = res.modes[k - 1]
        l_user = mode_over_atoms(m.eigenvector_canonical, res.free_atom_idxs, n)
        l_deck = np.asarray(l_user, dtype=float)[order]
        try:
            dq, took = raman_step_q(
                step["rule"], l_deck, delta_ang=delta,
                frequency_cm1=float(m.frequency_cm1),
                has_imag=bool(m.has_imag),
                zero_point_fraction=step["zero_point_fraction"])
        except ValueError as exc:
            raise VibrationUnreadable(f"{run.deck.name}: {exc}") from None
        if took != step["rule"]:
            forced.append(int(k))
        pushed.append((int(k), float(m.frequency_cm1), float(dq), l_deck))
    # EACH CALL BY THE ONE LAYOUT (`vibration_phases.optical_calls`), at
    # R₀ ± δQ·L -- the equilibrium at R₀.
    vector = {k: l_deck for k, _f, _dq, l_deck in pushed}
    frames = [(c, r0 if c.mode is None
               else displaced(r0, vector[c.mode], c.side * c.dq_amu12_ang))
              for c in optical_calls([(k, f, dq)
                                      for k, f, dq, _l in pushed])]
    if forced:
        # THE STEP AS PLANNED, in its one wording (`vibration.raman_step_words`):
        # the imaginary modes, which have no zero-point amplitude, named --
        # each pushed so where it runs.
        say("INFO", "vibration: each mode's calls planned, pushed by " + raman_step_words(
            step["rule"], delta_ang=delta,
            zero_point_fraction=step["zero_point_fraction"],
            imaginary_modes=forced))
    plan = Plan()
    # WHAT A CALL'S FOLDER HOLDS -- what is its own: the deck and the one
    # list of a planned point's (`runfiles.beside_the_deck`, ``planned``;
    # `runs-of-points.md` § 1.2, *What a planned point's folder holds*),
    # which a launch opening one again brings too, never the programs its
    # run script runs from `optical/` -- and the calculation's shared package
    # -- each species' pseudopotential, chosen and named by the rule the
    # engine seam asks too (`runfiles.pseudo_package`): SIESTA opens `<label>.psml` in the folder it runs
    # from and no other -- ALL FROM THE RUN'S OWN COPY in its `optical/`
    # (:func:`_optical_source`), never the stage's, which a prep may have
    # written again since the run was launched (`job-request.md` § 5).
    files = [here.deck_name,
             *beside_the_deck("siesta", "vibration", None, here.names,
                              planned=True)]
    shared = pseudo_package((p.name for p in files_in(files_from)),
                            folder=None)
    # EACH CALL'S START, recorded as every point's is (`runs-of-points.md`
    # § 1.2, § 3 op. 5, 11): the call of its phase's seed -- the force
    # constants' -- whose files the walk's loop step copies in just before
    # it runs.
    seed = phase(OPTICAL).seed[0]
    source = RunRef.at(here.root, here.place.point(Call(seed, seed).rel))
    for call, positions in frames:
        folder = here.place.point(call.rel)
        plan.folder(folder)
        # ...then the call's own over the copy's: its place record (a call
        # of the run, below it) and its coordinates.
        bring(plan, files, into=folder, from_dir=files_from)
        bring(plan, shared, into=folder, from_dir=files_from)
        calcdirs.record(folder, role=calcdirs.RUN, root=here.root, plan=plan)
        plan.text(folder / COORDINATES_FILE,
                  coordinates_text(run.elements, positions, species))
        write_continued_from(folder, source, plan=plan)
    plan.carry_out()
    # EACH CALL'S ENTRY in the run's index (`runpoints.add_point`): what it
    # is, what it needs -- the phases its row names -- and what plans it,
    # the force constants' call (`runs-of-points.md` § 2.3).
    planner = Call(phase(OPTICAL).planned_by, phase(OPTICAL).planned_by)
    for call, _positions in frames:
        e = point_entry(call, here.label)
        _rp.add_point(
            index, rel=e["rel"], words=e["words"], phase=e["phase"],
            round=e["round"], must_hold=e["must_hold"],
            verdict_counts=e["verdict_counts"],
            needs=[Call(n, n).rel for n in phase(OPTICAL).needs],
            planned_by=planner.rel,
            facts={**e["facts"],
                   "coordinates_sha256": sha256_of(
                       here.place.point(call.rel) / COORDINATES_FILE),
                   "coordinates_from": (
                       "the force-constant run's reference geometry"
                       if call.mode is None else
                       f"the reference geometry displaced by "
                       f"{call.side:+d} δQ along mode {call.mode}"),
                   "planned": stamp()})
    return len(frames)


def _deck_cited(deck: Path, species: Sequence[Tuple[str, int]]) -> dict:
    """``{name, sha256, keywords, blocks, pseudopotentials}`` -- the
    force-constant deck as the result cites it (`engines/vibration.md`
    § 6.2): every keyword and block it states, as it writes them, by their
    spelling, but its geometry (`parse.fdf.GEOMETRY_KEYS`), which the result
    states from its own source, the structure; and each species'
    pseudopotential -- the file SIESTA opened beside the deck,
    ``<label>.psml`` (`runfiles.PSEUDO_FILE`) -- by name and sha256, each of
    ``species``, the deck's as its atoms were read with it
    (:attr:`ForceConstantRun.species`).  The deck's sha256 is its file's
    alone."""
    spelled: dict = {}
    text = read_deck(deck)
    params, blocks = read_fdf(text, spelled_out=spelled)
    pseudos = [(label, fixed_name(PSEUDO_FILE, species=label))
               for label, _index in species]
    return {"name": deck.name, "sha256": sha256_of(deck),
            "keywords": {spelled.get(key, key): " ".join(value)
                         for key, value in params.items()
                         if key not in GEOMETRY_KEYS},
            "blocks": {spelled.get(key, key): [" ".join(r) for r in rows]
                       for key, rows in blocks.items()
                       if key not in GEOMETRY_KEYS},
            "pseudopotentials": [{"species": label, "name": name,
                                  "sha256": sha256_of(deck.parent / name)}
                                 for label, name in pseudos]}


def _optical_source(here: _RunHere) -> Path:
    """WHERE THE OPTICAL CALLS ARE FILLED FROM
    (`engines/vibration-siesta-run.md` § 2, *A run keeps its files*): the run's
    own copy of the optical phase's files -- its `optical/` container, which
    the opener filled from the stage's, the calculation's pseudopotentials with
    them, when it opened the run (`materialize.open_sweep_run`)."""
    return here.place.point(Call(OPTICAL).rel)


def _optical_deck(here: _RunHere) -> Path:
    """The optical deck each optical call copies
    (`engines/vibration-siesta-run.md` § 4), where :func:`_optical_source`
    finds it."""
    return _optical_source(here) / here.deck_name


def _optical_settings(here: _RunHere, index: dict) -> dict:
    """``/settings``: every optical keyword as the run's optical deck
    (:func:`_optical_deck`) writes it, the light's direction (its
    ``Optical.Vector``), the selection as asked and as applied, ``δ``, the
    Raman step (``{rule, zero_point_fraction}``), and the deck's whole text
    and sha256."""
    deck = _optical_deck(here)
    spelled: dict = {}
    params, blocks = read_fdf(read_deck(deck), spelled_out=spelled)
    keywords: dict = {}
    for key, value in params.items():
        if key.startswith(fdf_key("Optical")):
            keywords[spelled.get(key, key)] = " ".join(value)
    for key, rows in blocks.items():
        if key.startswith(fdf_key("Optical")):
            keywords[spelled.get(key, key)] = [" ".join(r) for r in rows]
    vector = blocks.get(fdf_key("Optical.Vector")) or []
    sel = (index.get("facts") or {}).get("selection") or {}
    return {"keywords": keywords,
            "direction": ([float(x) for x in vector[0][:3]] if vector
                          else None),
            "selection": {"asked": sel.get("asked"),
                          "applied": sel.get("applied")},
            "delta_ang": sel.get("delta_ang"),
            "step": sel.get("step"),
            "deck_name": deck.name,
            "deck_text": deck.read_text(encoding="utf-8"),
            "deck_sha256": sha256_of(deck)}


def _call_facts(here: _RunHere, folder: Path, spins) -> Tuple[dict, list]:
    """What a call's own files state of it (`engines/vibration-siesta-run.md`
    § 8): from its output, through SIESTA's one reading pass, the geometry it
    computed at (the deck's order), its SCF's iterations, total energy and the
    Fermi level of each spin channel in ``spins``
    (`siesta_grammar.fermi_levels`), and the build; from its session log, the
    engine's wall time (`wrapper_log`, the one source of it) -- with the
    output's reading where it gave none."""
    out = read_by_role(folder, here.names, ROLE_SIESTA_OUT)
    if out.outcome != READ:
        return {}, [out]
    facts: dict = {"engine_version": engine_version(
        out.data.get("runtime_info"))}
    step = next((s for s in reversed(out.data.get("steps") or [])
                 if s.get("coords")), None)
    if step is not None:
        scf = step.get("scf_history") or []
        facts.update(
            coords=structure_of(step["coords"]).positions,
            scf_iterations=len(scf) if scf else None,
            total_energy_ev=step.get("energy"),
            fermi_level_ev=(list(fermi_levels(scf[-1], spins)) if scf
                            else None))
    log = log_of_run(folder, here.label, here.names.stage)
    if log is not None:
        start = read_wrapper_log(log.read_text(encoding="utf-8",
                                               errors="replace"))
        if start:
            facts["engine_elapsed_s"] = start.get("engine_elapsed_s")
    return facts, []


def _call_spectrum(here: _RunHere, folder: Path, spins, grid
                   ) -> Tuple[dict, Optional[np.ndarray], list]:
    """A done call's spectrum, from its ``.EPSIMG`` read by its role: what
    its frame holds of it, the grid of photon energies it lies on, and its
    reading where it gave none -- a spectrum on other spin channels than the
    deck's ``spins``, or on another grid than ``grid``, the calls before it,
    a mismatch: the calls share one deck."""
    eps = read_by_role(folder, here.names, SIESTA_EPSIMG)
    if eps.outcome != READ:
        return {}, grid, [eps]
    e = eps.data
    why = None
    if e.spin != spins:
        why = (f"its spin channels {', '.join(e.spin)}, the deck's "
               f"{', '.join(spins) or 'none'}")
    elif grid is not None and not np.array_equal(e.energy_ev, grid):
        def span(x):
            return f"{len(x)} photon energies, {x[0]:g} to {x[-1]:g} eV"
        why = f"{span(e.energy_ev)}; the other calls' {span(grid)}"
    if why is not None:
        return {}, grid, [replace(eps, outcome=MISMATCH, data=None,
                                  words=f"{eps.file}: {why}")]
    return ({"f_sum": list(e.f_sum), "drude_wp2_ha2": list(e.drude_wp2_ha2),
             "eps2": e.eps2}, e.energy_ev if grid is None else grid, [])


def _call_gap(here: _RunHere, folder: Path, fermi) -> Tuple[dict, list]:
    """A done call's HOMO-LUMO gap, from its own eigenvalues about each
    channel's Fermi level ``fermi``, which its output stated
    (`siesta_eig_reader.Eig.homo_lumo_gap_ev`;
    `engines/vibration-raman.md` § 3): where its optical sum's pairs of
    states begin -- with their reading where they gave none."""
    eig = read_by_role(folder, here.names, SIESTA_EIG)
    if eig.outcome != READ:
        return {}, [eig]
    try:
        return {"homo_lumo_gap_ev": list(eig.data.homo_lumo_gap_ev(fermi))}, []
    except ValueError as exc:               # one Fermi level per channel
        return {}, [replace(eig, outcome=MISMATCH, data=None, words=str(exc))]


def _optical_payload(here: _RunHere, index: dict, calls, rows, *,
                     held: Optional[dict], res: Optional[SpectraResults]
                     ) -> Tuple[dict, bool, list]:
    """THE OPTICAL CALLS AS THEIR DATA FILE STATES THEM
    (`engines/vibration-siesta-run.md` § 8) -- ``(payload, whether it holds a
    call the file did not, the summary's lines)``: each of the run's
    ``calls`` a frame, by its index entry's mode, side, frequency and ``δQ``.
    A frame ``held``, the file as it stands, already states is copied; a call
    that ended since is read, from its own files (:func:`_call_facts`,
    :func:`_call_spectrum`, :func:`_call_gap`), and one that did not read
    whole is asked again.  Every frame's geometry is put in the user order
    through the reference's atom index map -- ``held``'s, else the result's,
    ``res``.  ``rows`` the calls' states: a call's facts where it ran and has
    ended, its spectrum and gap where it is done; what of either did not
    read, its line's."""
    # THE SPIN CHANNELS the calls compute, from the deck they share
    # (`Src/optical.F`: one, or up and down; none for a spin it stops on).
    deck = _optical_deck(here)
    spins = CHANNELS_BY_SPIN_COMPONENTS.get(SPIN_COMPONENTS.get(
        parse_fdf_params(read_deck(deck),
                         source=deck.name).spin_treatment), ())
    judged = {r["rel"]: r for r in rows if r.get("phase") == OPTICAL}
    if held is not None:
        reference = {k: held[k] for k in (
            "engine_version", "molbuilder_version", "structure",
            "atom_index_map", "masses_amu")}
        atoms = AtomIndexMap.from_dict(
            held["atom_index_map"],
            n_atoms=len(Structure.from_dict(held["structure"]).elements),
            source="the optical calls' atom_index_map")
    else:
        atoms = res.atom_index_map_stated()
        masses = res.equilibrium_masses_amu
        reference = {"engine_version": res.engine_version,
                     "molbuilder_version": res.molbuilder_version,
                     "structure": res.structure,
                     "atom_index_map": atoms.to_dict(),
                     "masses_amu": ([float(m) for m in masses]
                                    if masses is not None else None)}
    by_engine = atoms.as_listed_by_engine()
    there = {f["call"]: f for f in (held or {}).get("frames") or ()}
    grid = (np.asarray(held["photon_energy_ev"], dtype=float)
            if any(f["eps2"] is not None for f in there.values()) else None)
    run_rel = here.run_dir.relative_to(here.root).as_posix()
    version = None
    frames, lines, added = [], [], False
    for c in calls:
        row = _rp.entry_of(index, c.rel) or {}
        known = row.get("facts") or {}
        call = judged.get(c.rel) or {}
        done = bool(call.get("done"))
        f = there.get(c.rel)
        if f is not None and f["computed_in"] and not (done and (
                f["eps2"] is None or f["homo_lumo_gap_ev"] is None)):
            # THE FILE HAS IT ALREADY.
            frames.append(f)
            version = version or reference["engine_version"]
            continue
        f = {"call": c.rel, "mode": c.mode,
             "frequency_cm1": known.get("frequency_cm1"),
             "side": int(c.side or 0),
             "dq_amu12_ang": known.get("dq_amu12_ang"),
             "computed_in": ""}
        if call.get("ended") and (row.get("started") or row.get("taken_from")):
            # IT RAN, here or where it was taken over from: one left out, or
            # never reached, has no file to read.
            added = True
            folder = here.place.point(c.rel)
            facts, said = _call_facts(here, folder, spins)
            version = version or facts.get("engine_version")
            coords = facts.get("coords")
            # THE RUN THE CALL RAN IN: this one, or for a call taken over
            # the run its call folder lies in (`paths.run_folder_of`).
            f["computed_in"] = (
                run_folder_of(str(row["taken_from"])).as_posix()
                if row.get("taken_from") else
                run_rel if row.get("ended") is not None else "")
            # THE USER ORDER, through the map's own door
            # (`model/atom-index.md` § 5.3): the call's rows stand in the
            # engine's, as its deck lists them.
            f["position_ang"] = (by_engine.map_rows_to_user_order(coords)[0]
                                 .tolist() if coords is not None else None)
            f.update({k: facts.get(k) for k in (
                "scf_iterations", "total_energy_ev", "fermi_level_ev",
                "engine_elapsed_s")})
            if done:
                spectrum, grid, no = _call_spectrum(here, folder, spins, grid)
                f.update(spectrum)
                said += no
                if f["fermi_level_ev"] is not None:
                    gap, no = _call_gap(here, folder, f["fermi_level_ev"])
                    f.update(gap)
                    said += no
            lines.append(reading_line(said[0].outcome if said else READ,
                                      c.rel,
                                      "; ".join(r.words for r in said)))
        frames.append(f)
    return ({"label": here.label, "run": run_rel, "engine": "siesta",
             **reference,
             "engine_version": version or reference["engine_version"],
             "settings": _optical_settings(here, index),
             "photon_energy_ev": grid.tolist() if grid is not None else [],
             "spin": list(spins), "frames": frames}, added, lines)


def _citation(payload: Mapping[str, Any], path: Path) -> dict:
    """The result's citation of the optical calls' data file at ``path``,
    which holds ``payload`` (`spectra.results.checked_optical`): the file and
    its sha256, the direction, ``δ``, the Raman step, the selection, each
    mode's frequency and ``δQ`` -- each call's state is its run's, never the
    citation's."""
    settings = payload["settings"]
    return {"data_file": path.name, "data_sha256": sha256_of(path),
            "direction": settings["direction"],
            "displacement_ang": settings["delta_ang"],
            "step": settings["step"],
            "selection": settings["selection"],
            "modes": [{"mode": int(f["mode"]),
                       "frequency_cm1": f["frequency_cm1"],
                       "dq_amu12_ang": f["dq_amu12_ang"]}
                      for f in payload["frames"] if f["side"] == +1]}


def _force_constants(here: _RunHere, index: dict, rows
                     ) -> Optional[Tuple[ForceConstantRun, SpectraResults]]:
    """THE RUN'S FORCE CONSTANTS, read and analysed from its `fc` call's own
    files -- the call this run computed, or took over from the run that did
    (`engines/vibration-siesta-run.md` § 6), whose result lies at that run's
    root, never this one's -- with the `relax` call's record from the index:
    ``(run, result)``, what the run's result is written from and what the
    optical calls are planned by.  ``None`` where they are not in hand among
    ``rows``, by the one predicate
    (`siesta.vibration_phases.force_constants_in_hand`) -- a call that failed
    leaves its output and a partial `.FC`, and builds nothing
    (`engines/vibration-siesta-run.md` § 5).  An engine's file that does not
    read is raised with its reading's outcome (:func:`_engine_file`)."""
    if not force_constants_in_hand(rows):
        return None
    fc_dir = force_constants_call(here.run_dir)
    run = _run_read(fc_dir / here.deck_name, index)
    return run, result_of(run, **_relaxation_of(index))


def _run_read(deck, index: dict) -> ForceConstantRun:
    """THE FORCE-CONSTANT CALL AS THIS RUN READS IT, for its result and its
    planning alike (`engines/vibration.md` § 5.5,
    `engines/vibration-raman.md` § 3): the call's files read
    (:func:`read_force_constant_run`), and, for a stage that took the force
    constants over, its own `vibration` block -- which launch handed the run in
    its facts (`vibration_points._run_facts`), what it plans its optical calls
    by and writes its result by -- in place of the block of the deck the call
    was computed with; the force constants, the geometry and the atoms that
    call's."""
    run = read_force_constant_run(deck)
    own = (index.get("facts") or {}).get("vibration")
    return run if own is None else replace(run, record=own)


def _relaxation_of(index: dict) -> dict:
    """THE RUN'S RELAXATION, as :func:`result_of` takes it: the `relax`
    call's record from the run's ``index``, in today's shape -- one an
    older run's index carried in, taken over, its ``run_state`` its output's
    ending, written as its ``file_ending`` (`contract.ending_stated`) --
    and the run that computed it -- this one, or the run its `relax` call
    was taken over from, its stage read off the record
    (`runrecord.RunRef.stage`).  What the run's force constants are
    analysed with."""
    relax = _rp.entry_of(index, Call(RELAX, RELAX).rel) or {}
    origin = relax.get("taken_from")
    return {"relaxation": ending_stated(
                (relax.get("facts") or {}).get("relaxation")),
            "relaxation_stage": (command_stage(RunRef.read(origin).stage)
                                 if origin else None)}


def pick_call(deck) -> None:
    """THE PICK -- the vibration's own step ``pick``, run by the walk in the
    run's `optical/` before each optical call (`execution/runs-of-points.md`
    § 1.2, *The kind's pick*; `engines/vibration-raman.md` § 3): what is to
    come, composed now by the run's one door (`runpoints.rows_and_queue`) --
    the calls not yet picked in the order they will run by the stage's
    `raman-order`, read now, and its *Raman for* -- its first turn stamped
    picked (`runpoints.pick`), the pick recorded in the index's facts
    (``next``: the call and its mode, and its mode's weight then, read from
    the queue's words beside the call) and its folder named in `next-point`
    -- nothing when no mode on is left, which ends the calls.  Neither the
    turns nor the queue's words are written into the index (rule 4).  A line
    of `raman-order` read wrong is said and skipped, never the pick's
    failure."""
    here = _here(deck)
    index = _rp.read_index(here.index)
    for line in stage_weights(here.place.stage_dir)[1]:
        say("WARN", f"vibration: raman-order: {line!r} is not a mode from 1 "
            f"and a weight from 0 -- skipped")
    _rows, queue = _rp.rows_and_queue(index, here.run_dir)
    rel = _rp.pick(index, queue, stamp())
    entry = _rp.entry_of(index, rel) if rel else None
    call = Call.from_entry(entry) if entry else None
    index.setdefault("facts", {})["next"] = (
        {"call": call.name, "mode": call.mode,
         "weight": (queue.beside.get(rel) or {}).get("weight")}
        if call else None)
    _rp.write_index(here.index, index)
    _rp.write_next_point(here.folder, rel)
    say("INFO", f"vibration: the pick: {call.words()}" if call else
        f"vibration: the pick: nothing -- {queue.none_left}")


def record_call(deck, output, exit_code: int) -> None:
    """THE RECORD STEP of one call -- the vibration's own step ``after``,
    run by its report step once its end, exit and verdict are stamped,
    success or failure (`execution/runs-of-points.md` § 1.2;
    `engines/vibration-siesta-run.md` § 3): the `relax` call's relaxation
    record and its outcome; the force constants' analysis -- the optical
    calls planned, its outcome.  Run from ``point ended`` and,
    for a *Refine Raman* stage's taken-over `fc` call that plans again,
    from ``point planned``.  What it could not do is its call's, in the
    index (``step_error``), and its exit -- the report step says it; never
    the run's events, which are the report step's."""
    here = _here(deck)
    index = _rp.read_index(here.index)
    call = _call_of(here, index)
    output = Path(output)
    failed = None

    def _record_failed(what: str, exc: Exception) -> None:
        nonlocal failed
        say("ERROR", f"vibration: {what} -- {type(exc).__name__}: {exc}")
        _rp.stamp_step_error(index, call.rel, what,
                             f"{type(exc).__name__}: {exc}")
        _rp.write_index(here.index, index)
        failed = failed or exc

    if call.phase == RELAX and output.is_file():
        try:
            relaxation = _relaxation_record(output, here)
            _rp.note(index, call.rel, relaxation=relaxation)
            _rp.write_index(here.index, index)
        except Exception as exc:                        # noqa: BLE001
            _record_failed("the relaxation record was not read", exc)
        else:
            # ITS OUTCOME IN WORDS: words that cannot be composed are
            # logged, never the call's failure.
            try:
                continued = read_continued_from(here.folder)
                _rp.note(index, call.rel, outcome=_relaxation_outcome(
                    relaxation,
                    continued=(str(continued) if continued is not None
                               else None)))
                _rp.write_index(here.index, index)
            except Exception as exc:                    # noqa: BLE001
                say("WARN", f"vibration: the relaxation's outcome was not "
                    f"put in words -- {type(exc).__name__}: {exc}")
    if call.phase == FC and int(exit_code) == 0:
        try:
            # THE ANALYSIS, by the run's one reading of its force constants,
            # and the optical calls planned from it.
            got = _force_constants(here, index,
                                   _rp.rows_of(index, here.run_dir))
            if got is None:
                # NOT DONE by the one rule -- not converged, or no .FC --
                # so nothing to analyse; the call's row says why
                # (`engines/vibration-siesta-run.md` § 5).
                why = next(r["why"] for r in _rp.rows_of(index, here.run_dir)
                           if r["rel"] == call.rel)
                say("INFO", f"vibration: {call.words()} is not done -- "
                    f"{why}: nothing to analyse")
            else:
                run, res = got
                planned = _plan_optical(here, run, res, index)
                _rp.note(index, call.rel, modes=len(res.modes),
                         outcome=_force_constants_outcome(res, planned))
                _rp.write_index(here.index, index)
                say("INFO", f"vibration: {len(res.modes)} mode(s) from "
                    f"{Path(run.fc.path).name}; {planned} optical "
                    f"call(s) planned")
        except Exception as exc:                        # noqa: BLE001
            # THE ANALYSIS FAILED after a clean engine exit: nothing after
            # the force constants can run, and the run's end says so.
            _record_failed("the force-constant analysis failed", exc)
    if failed is not None:
        raise failed


#: THE STEPS :func:`main` RUNS -- the vibration's own, which the kind
#: table's ``steps`` name (`runwrap` refuses a step outside them at prep).
#: The bundle's entry answers ``loads`` beside them (`runwrap.LOADS_VERB`),
#: never a step.
VERBS = PLAN_VERB, RECORD_VERB, PICK_VERB = ("plan", "record", "pick")

_USAGE = (f"vibration: usage: {VIBRATION_BUNDLE} {PLAN_VERB} <deck> | "
          f"{RECORD_VERB} <deck> <output> --exit <rc> | {PICK_VERB} <deck>")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The bundle's verbs: the vibration's own steps, which a call's report
    steps run in their place (`execution/runs-of-points.md` § 1.2; the
    kind table's ``steps``) -- ``plan <deck>`` before a call's engine,
    ``record <deck> <output> --exit <rc>`` after it, ``pick <deck>`` in the
    run's `optical/` before each optical call.  0 when done, 1 when it could not be (the reason and
    its traceback in the session log), 2 when asked wrongly."""
    args = list(sys.argv[1:] if argv is None else argv)
    verb = args[0] if args else None
    try:
        if verb == PLAN_VERB and len(args) == 2:
            plan_call(args[1])
            return 0
        if (verb == RECORD_VERB and len(args) == 5 and args[3] == "--exit"
                and args[4].lstrip("-").isdigit()):
            record_call(args[1], args[2], int(args[4]))
            return 0
        if verb == PICK_VERB and len(args) == 2:
            pick_call(args[1])
            return 0
        say("ERROR", _USAGE)
        return 2
    except Exception as exc:                            # noqa: BLE001
        import traceback
        say("ERROR", f"vibration: {verb or 'the step'} failed -- "
            f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.atom_permutation",
                "molbuilder.calcdirs",
                "molbuilder.constants",
                "molbuilder.deck_record",
                "molbuilder.engine_atom_index",
                "molbuilder.identity",
                "molbuilder.jobset.planned",
                "molbuilder.parse.contract",
                "molbuilder.parse.by_role",
                "molbuilder.parse.engines.siesta_eig_reader",
                "molbuilder.parse.engines.siesta_epsimg_reader",
                "molbuilder.parse.engines.siesta_fc",
                "molbuilder.parse.engines.siesta_frames",
                "molbuilder.parse.engines.siesta_grammar",
                "molbuilder.parse.engines.siesta_reader",
                "molbuilder.parse.errors",
                "molbuilder.parse.fdf",
                "molbuilder.parse.types",
                "molbuilder.references",
                "molbuilder.paths",
                "molbuilder.persist",
                "molbuilder.run_plugins",
                "molbuilder.runfiles",
                "molbuilder.runpoints",
                "molbuilder.runrecord",
                "molbuilder.sidecars.spectra",
                "molbuilder.siesta.deck_lines",
                "molbuilder.siesta.vibration_phases",
                "molbuilder.spectra.methods",
                "molbuilder.spectra.optical_data",
                "molbuilder.spectra.results",
                "molbuilder.spectra.vibrational_analysis",
                "molbuilder.structure",
                "molbuilder.units",
                "molbuilder.vibration",
                "molbuilder.wrapper_log")
