"""A SIESTA vibration's displacement sweep, summarized: how converged its force constants are.

MODULE  spectra.displacement_sweep (L2; on the host, molbuilder installed)
ROLE    `jobset summarize task` on a vibration calculation with two or more
        force-constant stages (`engines/vibration.md` § 5.9): read each stage's
        result where its run wrote it -- its spectrum and its raw force
        constants -- compare them as a function of what the stages varied
        (the displacement, the mesh), and write ``<label>.fc-sweep.json`` at the
        calculation root with the table printed -- each mode matched by
        the one alignment of two calculations' modes
        (`normal_modes.aligned_modes`), a degenerate set as a set, read
        from each result as `vibration.DegenerateSet`
USED-BY spectra/vibration_sum.py (the vibration's summary, ``summarize task``);
        the sweep route (`web/blueprints/spectra.py`, ``GET
        /api/spectra/sweep``), which serves the record with each row's
        :func:`row_words` to the Results tab's sweep presenter
        (`lib/inspectors/fc-sweep.js`)

WHY (`science/normal-modes.md` § 4b.6 C).  A force constant is a finite
difference of forces: too small a nudge drowns in the SCF's noise, too large
picks up anharmonic terms.  The check is to take the force constants at two or
more nudges and see them agree -- the frequencies, ``ω(δ) ≈ ω(δ/2)``, and the
matrix they come from, ``H(δ) ≈ H(δ/2)``.  § 9's H₂ ladder showed why a mesh
stage belongs beside the δ stages: most of the drift there was the grid.

A SUMMARY OF RESULTS THAT EXIST, and nothing else (`engines/vibration.md`
§ 5.5, the user's rule for `summarize`).  Every stage's files stay where its
run wrote them -- its ``<label>.FC`` (SIESTA's raw force constants, eV/Å²),
its output (the forces at every displacement), its ``<label>.spectra.json``
(every mode, both eigenvector forms, the removed motions, the thermochemistry,
the stationarity verdict, the displacement SIESTA used).  The record names
each by its path from the calculation root and adds only what a comparison
derives: which mode of each stage is which mode of the reference, how
similar their shapes are, how far each frequency moved, how far the force
constants moved.  Nothing is recomputed from a stage's data except those
differences.  Each stage is read state first (`continuation.stage_result`):
a stage whose run holds its result carries that run's state where it is not
*complete* (`continuation.RunResult.state_not_complete`); a stage with no
result says why in the words `run_status` gives its attempt: not launched,
queued or running is ``pending`` -- never a failure -- and a run that failed,
ended without its result, or whose state does not read, is ``failed``; each
said with its state once (:func:`row_words`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional

import numpy as np

from ..jobset.ledger import rel_to
from ..structure import SAME_PLACE_ANG, farthest_apart
from ..units import UNIT_ON_A_PAGE

#: THE UNITS THE TABLE PRINTS, as a page shows each (`units.UNIT_ON_A_PAGE`).
_ANG, _FORCE, _FORCE_CONSTANT, _WAVENUMBER = (UNIT_ON_A_PAGE[u] for u in (
    "angstrom", "eV/angstrom", "eV/angstrom^2", "cm-1"))


class SweepError(Exception):
    """A sweep that cannot be summarized -- the message names what to run or
    describe first, ready to surface verbatim."""


def sweep_path(base_dir, label: str) -> Path:
    """The record's one spelling, composed through the run-file grammar."""
    from ..runfiles import ROLE_FC_SWEEP, compose
    return Path(base_dir) / compose(label, ROLE_FC_SWEEP)


def match_modes(reference, other, masses_amu) -> "tuple[list, list]":
    """Which mode of ``other`` is each mode of ``reference``, by SHAPE --
    the one alignment of two calculations' modes
    (`normal_modes.aligned_modes`, `engines/vibration-record.md` § 6): the
    mass-weighted eigenvectors over the free atoms both results share, assigned
    one to one so the total weight is largest, a degenerate set matched as a
    set and turned onto the reference's.  Returns ``(index, overlap)`` per
    reference mode -- the matched 0-based index in ``other`` (``None`` when
    ``other`` has fewer modes) and its overlap, after the turn, with the span
    of the reference mode's degenerate set (with the mode itself where it is in
    none), 1 for the same motion.

    Ranks are not identities for modes of no set: two near-degenerate modes
    swap order between two displacements, and comparing them by rank would
    compare different motions (a set's members are compared rank for rank
    within the set, :func:`mode_rows`).
    ``masses_amu`` are the free atoms' masses, in the rows' order.  Both
    results carry the same free atoms in the same order -- the caller's
    check (:func:`collect_sweep` refuses anything else), since a row of one
    is compared with the row of the other at the same position."""
    from .normal_modes import aligned_modes
    if not reference.modes or not other.modes:
        return [None] * len(reference.modes), [None] * len(reference.modes)
    rows = aligned_modes(
        [m.eigenvector_canonical for m in other.modes], masses_amu,
        _set_positions(other),
        [m.eigenvector_canonical for m in reference.modes], masses_amu,
        _set_positions(reference))
    index: List[Optional[int]] = [None if r is None else int(r[0])
                                  for r in rows]
    overlap: List[Optional[float]] = [None if r is None else float(r[4])
                                      for r in rows]
    return index, overlap


def mode_rows(ref, stages, masses_amu,
              tolerance_cm1: Optional[float] = None) -> List[Dict[str, Any]]:
    """THE SWEEP'S ROW OF EACH MODE OF THE REFERENCE STAGE (`engines/
    vibration.md` § 5.9): ``stages`` each ``(name, result)``, the reference
    among them; each mode matched by shape (:func:`match_modes`) -- a
    degenerate set as a set -- and, at each stage, its frequency, the mode it
    met, its change from the reference, its overlap, the spread across the
    stages and the flag at ``tolerance_cm1``.  A MEMBER OF A DEGENERATE SET
    IS COMPARED RANK FOR RANK: which member meets which is the two
    eigensolvers' turn, but the set's sorted frequencies are not -- so each
    member meets the other stage's member of its rank within the set, and a
    change of the set's split is seen; its overlap is its set's, the least
    of its members' with the set's span, one number for the set's rows."""
    matched = {name: match_modes(ref, res, masses_amu) for name, res in stages}
    set_of = {k: g for g in _set_positions(ref) for k in g}
    rows: List[Dict[str, Any]] = []
    for k, m in enumerate(ref.modes):
        freq, idx, ovl, delta = {}, {}, {}, {}
        members = set_of.get(k, [k])
        rank = sorted(members, key=lambda i: (
            float(ref.modes[i].frequency_cm1), i)).index(k)
        for name, res in stages:
            js = [matched[name][0][i] for i in members]
            if any(j is None for j in js):
                idx[name] = freq[name] = delta[name] = ovl[name] = None
                continue
            ovl[name] = min(matched[name][1][i] for i in members)
            j = sorted(js, key=lambda i: (float(res.modes[i].frequency_cm1),
                                          i))[rank]
            idx[name] = j + 1
            freq[name] = float(res.modes[j].frequency_cm1)
            delta[name] = freq[name] - float(m.frequency_cm1)
        present = [f for f in freq.values() if f is not None]
        spread = (max(present) - min(present)) if len(present) > 1 else None
        rows.append({
            "index_1based": k + 1,
            "frequency_cm1": freq,
            "matched_index_1based": idx,
            "overlap": ovl,
            "change_from_reference_cm1": delta,
            "spread_cm1": spread,
            "flagged": (None if tolerance_cm1 is None or spread is None
                        else bool(spread > float(tolerance_cm1))),
        })
    return rows


def _set_positions(result) -> List[List[int]]:
    """A result's degenerate sets (`vibration.DegenerateSet.of_rows`), each
    by its modes' places among the result's modes."""
    from ..vibration import DegenerateSet
    return [list(g.positions)
            for g in DegenerateSet.of_rows(result.degenerate_sets)]


def sweep_stages(calc) -> List[str]:
    """The stages of the vibration calculation ``calc`` that compute their
    own force constants, in ladder order -- on SIESTA each one run of
    points, its force constants among its calls
    (`engines/vibration-siesta-run.md`); two or more are a displacement sweep
    (§ 5.9).  A *Refine Raman* stage, which takes the first stage's over
    (`engines/vibration-raman.md` § 3), is none of them: it takes the force
    constants over -- a prepared stage as its prep recorded on its job
    (`Job.carried`; after prep a stage is read from prep's records alone,
    `execution/job-system.md` § 3), one not prepared by its resolved config
    (`ladder.resolved_stages`, as prep resolves it; the kind table's
    ``carried`` part, `kind_table.part_of` -- none on an engine that names
    none, each stage then computing its own) -- the first stage never, there
    being nothing before it to take."""
    from ..jobset.ladder import resolved_stages
    from ..kind_table import part_of
    from ..siesta.vibration_phases import FC
    names = [s.name for s in calc.task.stages]
    carried = {n: job.carried for n in names
               if (job := calc.job(n)) is not None}
    carried_phases = part_of(str(calc.task.calculation),
                             str(calc.task.engine), "carried")
    if len(carried) < len(names) and carried_phases is not None:
        resolved = dict(resolved_stages(calc.task, calc.template_text))
        carried.update((n, carried_phases(resolved[n])) for n in names
                       if n not in carried and n in resolved)
    return [n for k, n in enumerate(names)
            if k == 0 or FC not in (carried.get(n) or ())]


def why_no_sweep(calc) -> Optional[str]:
    """Why ``calc`` -- a vibration calculation -- has no displacement sweep
    to compare, in the sentence `summarize task` refuses with, or ``None``
    when it has one (`engines/vibration.md` § 5.9): fewer than two
    force-constant stages.  THE ONE RULE, asked by the sweep
    (:func:`collect_sweep`) and by the vibration's summary
    (`spectra/vibration_sum.py`) -- whether it composes a sweep, the rule
    its ``--tolerance-cm1`` is refused by, and, with
    `raman_stages.why_no_refinement`, its ``why_none`` -- and so by the verb
    and the task's next step."""
    names = sweep_stages(calc)
    if len(names) < 2:
        return (f"this vibration has {len(names)} force-constant stage(s) "
                f"({', '.join(names) or 'none'}): a sweep compares two or "
                f"more.  Describe another stage with its own fc_displacement "
                f"(or mesh_cutoff), prep and launch it, then summarize again")
    return None


def _varies(stage, prepared) -> Dict[str, Any]:
    """WHAT ``stage`` VARIES: the names its description overrides of the
    calculation's template (`engines/vibration.md` § 5.9), each at the
    value its prep recorded (`prepared_with`, ``prepared`` read once) --
    the value its runs computed, never the description's value since
    (`job-system.md`, *Changed after it ran*); a stage not prepared, the
    description's values."""
    from ..identity import stage_key
    own = dict(getattr(stage, "overrides", None) or {})
    was = next((v for k, v in prepared.items()
                if stage_key(k) == stage_key(stage.name)), None)
    if was is None:
        return own
    settings = was.get("settings") or {}
    return {k: settings.get(k, v) for k, v in own.items()}


class StageResult(NamedTuple):
    """ONE STAGE'S NEWEST RESULT, as :func:`stage_results` read it:
    ``got`` the one answer to *this stage's result*
    (`continuation.stage_result`, or `stage_shown`: the run, its state, detail and
    completeness, its reading, and the result's path), ``result`` that file
    read (`sidecars.spectra.parse_spectra_json`) -- ``None`` where the run
    holds none, or its file does not read."""
    stage: str
    got: Any
    result: Any = None


class StageResults(NamedTuple):
    """EVERY STAGE'S NEWEST RESULT, read once (:func:`stage_results`):
    ``loaded`` the stages whose newest run holds their result, each a
    :class:`StageResult`; ``pending`` and ``failed`` the others, each
    ``{stage, state, detail}`` with its ``attempt`` where it has one;
    ``each`` every stage's :class:`StageResult` by its name, a pending or
    failed stage's too -- what a reader of one stage is handed
    (`continuation.stage_rows`' ``source``)."""
    loaded: List[StageResult]
    pending: List[Dict[str, Any]]
    failed: List[Dict[str, Any]]
    each: Dict[str, StageResult]


class Shown(NamedTuple):
    """THE RUN A LOAD SHOWS, read once by the load (`web/spectra.md` § 7):
    ``reading`` its one reading (`runstatus.run_reading`'s `RunReading`,
    ``None`` for a run of one), ``path`` its result's file, ``result`` that
    file read and ``view`` its Raman at the laser asked
    (`raman.raman_view_of`; ``None`` where none was asked, or given) --
    handed to :func:`stage_results` and `raman_stages.raman_stages`, used
    only where the shown run is its stage's newest, never read again."""
    reading: Any
    path: Path
    result: Any
    view: Any = None


def _is(path, other) -> bool:
    """Whether two paths name one file or folder."""
    return (path is not None and other is not None
            and Path(path).resolve() == Path(other).resolve())


def stage_results(calc, names, *, shown: Optional[Shown] = None
                  ) -> StageResults:
    """EACH STAGE'S NEWEST RESULT, ITS RUN'S STATE FIRST, or the words for
    why none -- the one loop the sweep (:func:`collect_sweep`) and the Raman
    across stages (`spectra.raman_stages`) read a calculation's stages by,
    each stage read once (:class:`StageResults`): for each stage of
    ``names``, the one answer to *this stage's result*
    (`continuation.stage_result`; for a load, `stage_shown`), then its
    result read
    (`sidecars.spectra.parse_spectra_json`); a stage with none ``pending``
    -- not prepared, in the ready door's words (`jobset.ready.readiness`),
    or a run not ended -- or ``failed`` -- a run that ended without one,
    whose state does not read, or whose result does not -- each ``{stage,
    state, detail}``, with its ``attempt`` from the calculation root where
    it has one, in its pair's ``no_result`` sentence
    (`vibration_frames.no_result_words`).  ``shown`` -- the run a load
    shows, read once (:class:`Shown`) -- taken for its stage where it is
    that stage's newest run (`materialize.latest_attempt`): its reading
    handed to the answer, its result never read again
    (`engines/vibration-raman.md` § 5, note 2)."""
    from ..jobset.continuation import stage_result, stage_shown
    from ..jobset.materialize import latest_attempt
    from ..jobset.ready import readiness
    from ..kind_table import part_of
    from ..parse.dirs.job import NOT_ENDED_STATES
    from ..runfiles import ROLE_SPECTRA, compose
    from ..sidecars.spectra import SpectraJsonError, parse_spectra_json
    base = Path(calc.base)
    task = calc.task
    why_none = part_of(str(task.calculation), str(task.engine), "no_result")
    shown_run = (_run_folder(shown.path) if shown is not None else None)
    spectrum_name = compose(task.label, ROLE_SPECTRA)
    loaded: List[StageResult] = []
    pending: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    each: Dict[str, StageResult] = {}
    for name in names:
        # ITS NEWEST RUN'S STATE, THEN ITS RESULT -- the run's own, at its
        # root for a run of points (`engines/vibration-siesta-run.md` § 2)
        # -- through the one answer to *this stage's result*
        # (`continuation.stage_result`; `running-a-job.md` § 4.2); the
        # shown run's reading where it is this stage's newest, and for a
        # load every other stage's as it is shown.
        mine = (shown_run is not None
                and _is(latest_attempt(calc.home(name).dir), shown_run))
        got = (stage_result(calc, name, ROLE_SPECTRA) if shown is None else
               stage_shown(calc, name, ROLE_SPECTRA, reading=(
                   shown.reading.reading if mine
                   and shown.reading is not None else None)))
        each[name] = StageResult(name, got)
        if got.run is None:
            # NOT PREPARED, in the ready door's words: ready, and what it
            # takes, or waiting, and what for (`jobset.ready`).
            r = readiness(calc, name)
            pending.append({"stage": name, "state": r.state,
                            "detail": r.detail})
            continue
        attempt = got.run
        if got.path is None:
            # NO RESULT, in its pair's one sentence for a run that holds no
            # vibration result, naming the run and saying the state it was
            # read in, and its way on (the kind table's ``no_result``).
            # Not ended is pending; any other -- ended, or unreadable --
            # failed.
            entry = {"stage": name, "attempt": rel_to(base, attempt),
                     "state": got.state,
                     "detail": (why_none(calc, got) if why_none is not None
                                else got.detail)}
            (pending if got.state in NOT_ENDED_STATES else failed).append(
                entry)
            continue
        try:
            res = (shown.result if mine and _is(got.path, shown.path)
                   else parse_spectra_json(got.path))
        except SpectraJsonError as exc:
            failed.append({"stage": name, "attempt": rel_to(base, attempt),
                           "state": "unreadable",
                           "detail": f"{spectrum_name} could not be read: "
                                     f"{exc}"})
            continue
        each[name] = StageResult(name, got, res)
        loaded.append(each[name])
    return StageResults(loaded, pending, failed, each)


def _run_folder(path) -> Optional[Path]:
    """The run folder the file at ``path`` lies in (`calcdirs.Where`'s
    ``run_folder``), or ``None``."""
    from ..calcdirs import where
    p = Path(path)
    run = where(p if p.is_dir() else p.parent).run_folder
    return Path(run) if run is not None else None


def collect_sweep(calc, *,
                  tolerance_cm1: Optional[float] = None) -> Dict[str, Any]:
    """The sweep record of the calculation ``calc`` (as the verb opened it,
    A16): every force-constant stage's newest attempt, read where its
    run wrote it, and the comparison.  Raises :class:`SweepError` when there
    is nothing a sweep can be: fewer than two force-constant stages, no stage with a result yet, or stages that describe different atoms or were
    measured at different geometries."""
    from ..parse.sidecars.fc_sweep import SWEEP_SCHEMA
    from .. import __version__ as _mb_version
    from ..runrecord import stamp
    from ..engine_atom_index import convert_from_engine_numbering
    from ..identity import TASK
    from ..jobset.commands import block, launch_lines, rollback
    from ..constants import (EV_PER_ANG2_TO_HARTREE_PER_BOHR2,
                             HARTREE_BOHR_EV_ANGSTROM_ASE)
    from ..parse.engines.siesta_fc import hessian_from_fc
    from ..parse.errors import ParseError
    from ..runs import on_label_at, run_of
    from .siesta_vibration import read_force_constant_run
    from ..siesta.vibration_phases import FC, force_constants_call, phase
    from ..template import catalogue, setting_label, one

    base, task = Path(calc.base), calc.task
    why = why_no_sweep(calc)
    if why:
        raise SweepError(why)
    names = sweep_stages(calc)
    by_name = {s.name: s for s in task.stages}
    # WHAT EACH STAGE WAS PREPARED WITH (`job-system.md`, *Changed after it
    # ran*): a value its runs computed, never the description's since.
    from ..jobset import prepared_with
    try:
        prepared = prepared_with.read(base)
    except ValueError as exc:
        raise SweepError(str(exc)) from exc

    # WHAT A STAGE VARIES, with the unit the catalogue gives it -- the
    # value alone (`fc_displacement = 0.02`) reads as the Å beside it.
    _items = catalogue()

    def _unit(item: str) -> Optional[str]:
        it = one(_items, item, engine=task.engine)
        return getattr(it, "unit", None) or None

    stages: List[Dict[str, Any]] = []
    loaded = []
    got_all, pending, failed, _each = stage_results(calc, names)
    for name, got, res in got_all:
        attempt, spectrum = got.run, got.path
        meta = dict(res.engine_metadata or {})
        # THE FORCE CONSTANTS the engine left: the `fc` call's, in its
        # folder below the run (`vibration_phases.force_constants_call`).
        fc_file = on_label_at(force_constants_call(attempt),
                              phase(FC).products[0])
        rx = dict(res.relaxation or {})
        f_eh = rx.get("max_force_eh_bohr")
        overrides = _varies(by_name[name], prepared)
        stages.append({
            "name": name,
            "attempt": rel_to(base, attempt),
            "spectrum": rel_to(base, spectrum),
            "fc_file": (rel_to(base, fc_file) if fc_file is not None
                        else None),
            # WHAT THIS STAGE VARIES -- the stage's own overrides of the
            # calculation's template, each at the value it was prepared with
            # (:func:`_varies`) -- and the unit each value is in, the
            # catalogue's.
            "varies": overrides,
            "varies_units": {k: _unit(k) for k in overrides},
            "fc_displacement_ang": meta.get("fc_displacement_ang"),
            "fc_range_engine_1based": meta.get("fc_range_engine_1based"),
            "fc_asymmetry_max_ev_ang2": meta.get("fc_asymmetry_max_ev_ang2"),
            "n_modes": len(res.modes),
            "removed_motions": dict(res.removed_motions or {}).get("count"),
            "stationary": rx.get("converged"),
            "max_force_free_ev_ang": (None if f_eh is None else
                                      float(f_eh) * HARTREE_BOHR_EV_ANGSTROM_ASE),
            "force_criterion_ev_ang": meta.get(
                "reference_force_criterion_ev_ang"),
            "engine_version": res.engine_version,
            # ITS RUN'S STATE where it is not *complete* -- a run still
            # going, or one that failed, holding its result
            # (`engines/vibration.md` § 5.9).
            **got.state_not_complete,
        })
        loaded.append((name, res, fc_file, meta))
    if not loaded:
        raise SweepError(
            "no force-constant stage has a result yet: "
            + "; ".join(f"{p['stage']}: {row_words(p)}"
                        for p in pending + failed))

    ref_name, ref, ref_fc_file, ref_meta = loaded[0]
    attempt_of = {s["name"]: s["attempt"] for s in stages}
    for name, res, _f, _m in loaded[1:]:
        if (list(res.free_atom_idxs) != list(ref.free_atom_idxs)
                or list(res.equilibrium_elements or [])
                != list(ref.equilibrium_elements or [])):
            raise SweepError(
                f"stages {ref_name!r} and {name!r} describe different atoms "
                f"(free atom indices {list(ref.free_atom_idxs)} against "
                f"{list(res.free_atom_idxs)}): not one calculation's sweep")
        # ONE GEOMETRY, or the comparison is not a displacement's: each
        # result states the geometry its force constants were taken at
        # (`engines/vibration.md` § 6.10, part 3) -- a later stage takes the
        # first stage's relaxation over (§ 5.9), but one launched cold relaxed
        # on its own, and one that took it before the first stage relaxed
        # again holds the older one -- so two relaxations would be reported
        # as the displacement's effect.  One geometry by the structure's rule
        # of two places (`structure.SAME_PLACE_ANG`, `farthest_apart`): one
        # geometry agrees exactly, and the rule absorbs a file's rounding.
        moved = None
        if (res.equilibrium_positions_ang is not None
                and ref.equilibrium_positions_ang is not None):
            moved = farthest_apart(res.equilibrium_positions_ang,
                                   ref.equilibrium_positions_ang)[1]
        if moved is None or moved > SAME_PLACE_ANG:
            where = (f"an atom moved {moved:.2e} {_ANG} between them" if moved
                     is not None else "one of them states no geometry")
            lead = (f"stages {ref_name!r} and {name!r} were measured at "
                    f"different geometries ({where}): a displacement sweep "
                    f"compares one geometry's force constants, and this "
                    f"would report the geometry's change as the "
                    f"displacement's.  ")
            if (bool((ref.relaxation or {}).get("enabled"))
                    != bool((res.relaxation or {}).get("enabled"))):
                # THEY DIFFER IN WHETHER THEY RELAXED, as the two results
                # state it -- one stated relaxed, the other relaxed: neither
                # took its relaxation from the other (engines/vibration.md
                # 5.9).
                raise SweepError(
                    lead + f"{name!r} takes no relaxation from {ref_name!r}: "
                    f"one of them ran with {setting_label('already_relaxed')} on "
                    f"and the other relaxed.  Set "
                    f"{setting_label('already_relaxed')} alike on every stage, "
                    f"from the state saved "
                    f"before their groups' first launch: " + rollback("their groups' first launch",
                                           base=base))
            raise SweepError(
                lead + f"A later stage takes the first stage's relaxation "
                f"from its newest run at its first launch"
                f"; one launched --cold relaxed on "
                f"its own, and one that took it before the first stage "
                f"relaxed again holds the older one.  To measure {name!r} "
                f"at the geometry {ref_name!r} was measured at, launch it "
                f"again taking that relaxation --\n"
                + block(launch_lines(TASK, name, base=base,
                                     typed=(("--from",
                                             attempt_of[ref_name]),))))

    # WHICH MODE IS WHICH, by shape, against the first stage with a result
    # -- its free atoms weighted by the masses the result states.
    masses = ref.atoms_weighted(ref.free_atom_idxs)[1]
    modes = mode_rows(ref, [(name, res) for name, res, _f, _m in loaded],
                      masses, tolerance_cm1)

    # THE FORCE CONSTANTS THEMSELVES, H(δ) against the reference's, over the
    # block both runs nudged -- in eV/Å².
    constants: List[Dict[str, Any]] = []
    rng = ref_meta.get("fc_range_engine_1based") or []
    # SIESTA's atom numbers through the one door (`engine_atom_index`).
    displaced = (list(range(convert_from_engine_numbering(int(rng[0]), "siesta"),
                            convert_from_engine_numbering(int(rng[1]), "siesta") + 1))
                 if len(rng) == 2 else [])

    def _hessian(fc_file: Path):
        """``(H, None)`` of the force-constant call ``fc_file`` lies in,
        read whole by the call's one reader -- a call continued over runs
        from each of its runs (`engines/vibration-siesta-run.md` § 6) -- or
        ``(None, why)``."""
        call = run_of(fc_file.parent)
        if call is None or call.deck is None or call.stdout is None:
            return None, (f"{rel_to(base, fc_file.parent)} holds no "
                          f"force-constant deck and output beside its "
                          f"{fc_file.name}")
        try:
            fc = read_force_constant_run(call.deck).fc
            return (hessian_from_fc(fc, displaced)
                    / EV_PER_ANG2_TO_HARTREE_PER_BOHR2), None
        except (ParseError, OSError, ValueError) as exc:
            return None, f"{rel_to(base, fc_file)} could not be read: {exc}"

    H_ref, ref_why = None, "a force-constant file is missing"
    if ref_fc_file is not None and displaced:
        H_ref, ref_why = _hessian(ref_fc_file)
    for name, res, fc_file, meta in loaded[1:]:
        entry: Dict[str, Any] = {"stage": name, "against": ref_name,
                                 "max_abs_change_ev_ang2": None,
                                 "relative_change": None}
        if H_ref is None:
            entry["why"] = ref_why
        elif fc_file is None:
            entry["why"] = "a force-constant file is missing"
        elif (meta.get("fc_range_engine_1based") or []) != rng:
            entry["why"] = "the two runs nudged different atoms"
        else:
            H, why = _hessian(fc_file)
            if H is None:
                entry["why"] = why
                constants.append(entry)
                continue
            ix = np.ix_(displaced, displaced)
            d = np.abs(H[ix] - H_ref[ix])
            scale = float(np.max(np.abs(H_ref[ix]))) if d.size else 0.0
            entry["max_abs_change_ev_ang2"] = float(d.max()) if d.size else 0.0
            entry["relative_change"] = (entry["max_abs_change_ev_ang2"] / scale
                                        if scale > 0 else None)
        constants.append(entry)

    record: Dict[str, Any] = {
        "schema": SWEEP_SCHEMA,
        "label": task.label,
        "generated_at": stamp(),
        "molbuilder_version": str(_mb_version),
        "reference_stage": ref_name,
        "tolerance_cm1": (None if tolerance_cm1 is None
                          else float(tolerance_cm1)),
        "stages": stages,
        "modes": modes,
        "force_constants": constants,
        "pending": pending,
        "failed": failed,
    }
    return record


def write_sweep(base_dir, record: Dict[str, Any]) -> Path:
    """Write the record at the calculation root, atomically."""
    from ..persist import write_json
    out = sweep_path(base_dir, record["label"])
    write_json(out, record)
    return out


def _varies_text(stage: Dict[str, Any]) -> str:
    """What a stage varied, each value with its unit -- or the template's."""
    units = stage.get("varies_units") or {}
    return ", ".join(
        f"{k} = {v}" + (f" {units[k]}" if units.get(k) else "")
        for k, v in (stage.get("varies") or {}).items()
    ) or "(the template's own values)"


def _cell(m: Dict[str, Any], name: str, reference: str) -> str:
    """One mode at one stage: its frequency and -- beside the reference --
    the change, the shapes' overlap, and the mode it matched when that is
    not the same rank."""
    f = m["frequency_cm1"].get(name)
    if f is None:
        return "--"
    if name == reference:
        return f"{f:.1f}"
    j = m["matched_index_1based"].get(name)
    o = m["overlap"].get(name)
    d = m["change_from_reference_cm1"].get(name)
    parts = ([f"{d:+.2f}"] if d is not None else []) \
        + ([f"ovl {o:.4f}"] if o is not None else []) \
        + ([f"as #{j}"] if j is not None and j != m["index_1based"] else [])
    return f"{f:.1f} ({'; '.join(parts)})" if parts else f"{f:.1f}"


def sweep_table_text(record: Dict[str, Any]) -> str:
    """The record, printed: each stage -- what it varied and in what unit,
    the displacement SIESTA used, its files, its stationarity with the
    largest force and the criterion, its modes and removed motions, its
    SIESTA, and its run's state where it is not *complete* -- then every
    mode's frequency at every stage with the change, the overlap and the
    matched mode, the force-constant changes, and the stages without a
    result, each with its state (`engines/vibration.md` § 5.9)."""
    from ..parse.dirs.job import its_run_words
    stages = record["stages"]
    names = [s["name"] for s in stages]
    ref = record["reference_stage"]
    others = record["pending"] + record.get("failed", [])
    w = max([len(n) for n in names] + [len(p["stage"]) for p in others]
            + [len("stage")])
    pad = " " * (w + 4)
    lines = [f"displacement sweep -- {record['label']}: "
             f"{len(names)} stage(s) with a result"
             + (f", {len(record['pending'])} pending"
                if record["pending"] else "")
             + (f", {len(record['failed'])} failed"
                if record.get("failed") else "")
             + f"; modes matched by shape to {ref!r}"]
    for s in stages:
        d = s.get("fc_displacement_ang")
        a = s.get("fc_asymmetry_max_ev_ang2")
        st = s.get("stationary")
        f, c = s.get("max_force_free_ev_ang"), s.get("force_criterion_ev_ang")
        lines.append(
            f"  {s['name']:<{w}}  delta "
            + (f"{d:.5f} {_ANG}" if isinstance(d, (int, float)) else "--")
            + f"   varies: {_varies_text(s)}")
        lines.append(
            f"{pad}{s['attempt']}: {Path(s['spectrum']).name}"
            + (f", {Path(s['fc_file']).name}" if s.get("fc_file") else
               ", no force-constant file")
            # ITS RUN'S STATE where not *complete*, in the one wording,
            # its joiner with it.
            + (its_run_words(s['state'], s.get('detail'))
               if s.get("state") else ""))
        lines.append(
            f"{pad}stationary: "
            + ("yes" if st else "NO" if st is False else "--")
            + (f" (largest free-atom force {f:.4g} {_FORCE}" if f is not None
               else " (largest free-atom force --")
            + (f", criterion {c:g})" if c is not None else ")")
            + f"; {s.get('n_modes', '--')} modes, "
            + f"{s.get('removed_motions', '--')} motions removed; "
            + "asymmetry "
            + (f"{a:.4g} {_FORCE_CONSTANT}" if isinstance(a, (int, float))
               else "--")
            + f"; SIESTA {s.get('engine_version') or '--'}")
    cells = [[str(m["index_1based"])]
             + [_cell(m, n, ref) for n in names]
             + [f"{m['spread_cm1']:.2f}" if m.get("spread_cm1") is not None
                else "--"]
             + ([{True: "over", False: "ok", None: "--"}[m["flagged"]]]
                if record.get("tolerance_cm1") is not None else [])
             for m in record["modes"]]
    head = ["mode"] + [f"{n} ({_WAVENUMBER})" for n in names] + ["spread"] \
        + (["flag"] if record.get("tolerance_cm1") is not None else [])
    widths = [max(len(r[i]) for r in cells + [head]) for i in range(len(head))]
    lines.append("  " + "  ".join(h.rjust(wd) for h, wd in zip(head, widths)))
    for r in cells:
        lines.append("  " + "  ".join(c.rjust(wd) for c, wd in zip(r, widths)))
    for c in record.get("force_constants", ()):
        if c.get("max_abs_change_ev_ang2") is None:
            lines.append(f"  force constants {c['stage']} vs {c['against']}: "
                         f"not compared ({c.get('why')})")
        else:
            rel = c.get("relative_change")
            lines.append(
                f"  force constants {c['stage']} vs {c['against']}: "
                f"max |dH| {c['max_abs_change_ev_ang2']:.4g} "
                f"{_FORCE_CONSTANT}"
                + (f" ({100.0 * rel:.3g}% of the largest)" if rel is not None
                   else ""))
    for p in record["pending"]:
        lines.append(f"  {p['stage']:<{w}}  pending -- {row_words(p)}")
    for p in record.get("failed", []):
        lines.append(f"  {p['stage']:<{w}}  FAILED -- {row_words(p)}")
    return "\n".join(lines)


def row_words(row: Mapping[str, Any]) -> str:
    """A STAGE WITHOUT A RESULT IN WORDS, its state said once (`engines/
    vibration.md` § 5.9): a run's row (one naming its ``attempt``) by its
    ``detail`` alone -- the one sentence for a run that holds no result,
    which names the run and says its state, or its result's reader's words;
    a stage with no run yet by its ``state`` and the ready door's
    ``detail``.  The record's printed table and its refusal say it; the
    sweep route serves it beside each row (``GET /api/spectra/sweep``),
    which the Results tab's table shows (`fc-sweep.js`)."""
    if row.get("attempt"):
        return str(row.get("detail") or row.get("state") or "")
    detail = row.get("detail")
    return f"{row['state']}: {detail}" if detail else str(row["state"])


__all__ = ["SweepError", "sweep_path", "match_modes", "mode_rows",
           "why_no_sweep",
           "collect_sweep", "write_sweep",
           "sweep_table_text", "row_words"]
