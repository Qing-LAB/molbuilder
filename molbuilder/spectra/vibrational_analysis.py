"""A vibration's result from its second-derivative block -- the analysis, engine-neutral.

MODULE  spectra.vibrational_analysis (L2; numpy, the standard library and its
        siblings -- nothing that needs the package installed)
ROLE    the harmonic analysis's RESULT: a second-derivative block over the free
        atoms, the masses and the geometry with its held set and frame ->
        :class:`~molbuilder.spectra.results.SpectraResults`
USED-BY spectra/siesta_vibration.py (the SIESTA job's finish); any route that
        holds a block
TRAVELS in ``mb_vibration.pyz`` beside each call of a SIESTA vibration
        (`runwrap.members`)

The science is `engines/vibration.md` § 4.5 and `science/normal-modes.md`:
the free-free block of the TRUE second derivatives, mass-weighted and
diagonalised in the complement of the whole-body motions the held geometry
permits -- one harmonic path, `normal_modes.vibrational_modes` (R1-R4), which
the PySCF deck imports from `mb_pyscf.pyz` and every other route calls here,
with the steps after it -- the wavenumbers, the display form, the thermo grid
-- from the same module.  What this module adds is the rest of the ONE result
both engines write (§ 6): the removed motions, the stationarity verdict at the
geometry the block belongs to, and every per-atom row in the user order.

WHAT A CALLER HANDS IN, AND IN WHICH ORDER.  Everything per-atom -- the
block, the masses, the positions, the elements, the held set, the reference
forces -- is in the order the block was computed in: a sorted copy's, when
the deck was written from one (held atoms first for a SIESTA force-constant
run, § 5.2).  ``permutation`` is that copy's record, and every row this
module writes goes back to the user order through it, once
(`atom_permutation.Permutation`, I7); without one the block's order IS the
user order.

WHAT A CALLER SAYS FOR ITS ROUTE: the engine and its version, the Methods
paragraph, the route's own ``engine_metadata`` and ``config``, and one
sentence on how the geometry was reached (``geometry_note``) -- a
force-constant run relaxes nothing, and its result says so.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np

# TWO WAYS, because this module travels beside the job (see the header).
try:                                        # inside molbuilder
    from ..atom_permutation import (AtomIndexMap, Permutation,
                                    map_rows_to_user_order, map_to_user_index)
    from ..constants import HARTREE_BOHR_EV_ANGSTROM_ASE
    from ..identity import (LAUNCHED_WAY_BACK, LAUNCH_MODE_NOTE,
                            launched_way_back,
                            checkpoint_words, launch_as_typed)
    from .methods import extract_citation_keys
    from .normal_modes import (display_form, free_block, frequencies_cm1,
                               vibrational_modes, vibrational_only_thermo)
    from .results import (PHASE_COMPLETE, PHASE_NOT_REQUESTED, ROUTE_NONE,
                          SCHEMA_VERSION, ModeData, SpectraResults,
                          relaxation_block, removed_motions_of)
    from ..runfiles import TASK_FILE
    from ..runrecord import stamp
    from ..vibration import is_imaginary
except ImportError:                         # beside a job, in mb_vibration.pyz
    from atom_permutation import (AtomIndexMap, Permutation,  # type: ignore
                                  map_rows_to_user_order, map_to_user_index)
    from constants import HARTREE_BOHR_EV_ANGSTROM_ASE
    from identity import (LAUNCHED_WAY_BACK, LAUNCH_MODE_NOTE,
                          launched_way_back,
                          checkpoint_words, launch_as_typed)
    from methods import extract_citation_keys
    from normal_modes import (display_form, free_block, frequencies_cm1,
                              vibrational_modes, vibrational_only_thermo)
    from results import (PHASE_COMPLETE, PHASE_NOT_REQUESTED, ROUTE_NONE,
                         SCHEMA_VERSION, ModeData, SpectraResults,
                         relaxation_block, removed_motions_of)
    from runfiles import TASK_FILE  # type: ignore[no-redef]
    from runrecord import stamp  # type: ignore[no-redef]
    from vibration import is_imaginary  # type: ignore[no-redef]

def vibrational_analysis(hessian, masses_amu: Sequence[float],
                         positions_ang, elements: Sequence[str],
                         held: Sequence[int], *,
                         axis_kind: Sequence[str],
                         cell=None,
                         permutation: Optional[Permutation] = None,
                         structure: Optional[Mapping[str, Any]] = None,
                         engine: str,
                         engine_version: str = "",
                         molbuilder_version: str = "",
                         methods_text: str = "",
                         geometry_note: str = "",
                         reference_forces_ev_ang=None,
                         force_criterion_ev_ang: Optional[float] = None,
                         already_relaxed: bool = False,
                         ladder_relaxation: Optional[Mapping[str, Any]] = None,
                         relaxation_stage: Optional[str] = None,
                         temperature_K: float,
                         config: Optional[Mapping[str, Any]] = None,
                         engine_metadata: Optional[Mapping[str, Any]] = None,
                         timestamp: Optional[str] = None) -> SpectraResults:
    """The result of a harmonic analysis over ``hessian``.

    ``hessian`` is the second-derivative table, shape ``(n, n, 3, 3)`` in
    Hartree/Bohr², filled at least over the free atoms (the one path slices
    that block); ``masses_amu``, ``positions_ang`` (the geometry the block was
    taken at), ``elements`` and ``held`` (0-based) are per atom, all in the
    block's order.  ``axis_kind`` and ``cell`` say which whole-body turns
    survive (R3).

    ``reference_forces_ev_ang`` are the forces at that geometry, in the same
    order; with ``force_criterion_ev_ang`` -- the description's own
    `relax_force_tol` -- stationarity is judged as the largest absolute
    Cartesian component over the free atoms (R5, `engines/vibration.md`
    § 5.5).  ``already_relaxed`` is the person's statement, carried as made.
    ``ladder_relaxation`` is the relaxation record of the stage that relaxed
    first (`parse.contract.relaxation_of_output`): the result then says the
    relaxation ran, how many steps it took, carries the record whole
    (``relaxation.record``), and ``phase_relaxation`` is complete; without
    it the phase is `not requested`.  ``relaxation_stage`` names that stage,
    for the remedy (:func:`nonstationary_remedy`), beside this one, ``config``'s
    ``stage``.  ``structure`` is the
    equilibrium structure, whole and in the user order --
    ``Structure.to_dict(view=False)``, the one serialiser
    (`engines/vibration.md` § 6.10, part 1) -- which the result states; the reader checks its atom count,
    coordinates and held label against the result's own.

    Raises ``ValueError`` naming the mismatch -- every atom held, a
    permutation or a force table that does not fit the atoms.
    """
    elements = [str(e) for e in elements]
    n = len(elements)
    R = np.asarray(positions_ang, dtype=float).reshape(-1, 3)
    masses = np.asarray(masses_amu, dtype=float).reshape(-1)
    if R.shape[0] != n or masses.shape[0] != n:
        raise ValueError(
            f"{n} elements, {R.shape[0]} positions and {masses.shape[0]} "
            f"masses: every per-atom input describes the same atoms")
    if permutation is not None and permutation.n_atoms != n:
        raise ValueError(
            f"the recorded permutation describes {permutation.n_atoms} atoms; "
            f"the block has {n}")
    held_b = sorted({int(i) for i in held})
    free_b = [i for i in range(n) if i not in set(held_b)]
    if not free_b:
        raise ValueError("every atom is held: there is nothing to vibrate")

    lam, L_b, patterns_b = vibrational_modes(
        hessian, masses, R, held_b, tuple(axis_kind), cell=cell)
    freqs_cm1 = frequencies_cm1(lam)

    # BACK TO THE USER ORDER, through the record's one inversion (I7) -- or
    # none, for a run in the user order: every per-atom row this result
    # carries follows the user index.
    L, free_atom_idxs = map_rows_to_user_order(permutation, L_b, free_b, n)
    patterns, _ = map_rows_to_user_order(permutation, patterns_b, free_b, n)
    frozen_atom_idxs = sorted(map_to_user_index(permutation, held_b, n))
    everyone = list(range(n))
    positions_in, _ = map_rows_to_user_order(permutation, R, everyone, n)
    masses_in, _ = map_rows_to_user_order(permutation, masses, everyone, n)
    elements_in, _ = map_rows_to_user_order(
        permutation, np.asarray(elements, dtype=object), everyone, n)
    elements_in = [str(e) for e in elements_in]
    # THE FORCE CONSTANTS AS THE RESULT STATES THEM (§ 6.2): the block this
    # path took, its free atoms in the free list's order -- the user order,
    # the block's own rows of them put in it through the record's one
    # inversion (I7), both atom axes.
    force_constants = free_block(
        hessian, map_rows_to_user_order(permutation, free_b, free_b, n)[0])

    display = display_form(L)
    modes = []
    for k, f in enumerate(freqs_cm1):
        modes.append(ModeData(
            index_1based=k + 1,
            frequency_cm1=float(f),
            raman_activity_a4_amu=None,
            ir_intensity_km_mol=None,
            eigenvector_canonical=L[k],
            eigenvector_display=display[k],
            # IMAGINARY BY THE ONE RULE (`vibration.is_imaginary`), the PySCF
            # script's too: the wavenumber's sign.
            has_imag=is_imaginary(f),
        ))

    n_rigid = int(len(patterns))
    # THE ONE VIBRATIONAL-ONLY BLOCK both routes write (`normal_modes`,
    # `engines/vibration.md` § 4.7): a route that hands in only a block
    # reports no electronic energy, so its sums stand on none.
    thermo = vibrational_only_thermo(
        [m.frequency_cm1 for m in modes], [m.has_imag for m in modes],
        temperature_K, n_rigid=n_rigid,
        why="this route hands in the force constants alone and carries no "
            "electronic energy")

    relaxation = _stationarity(reference_forces_ev_ang, n, free_b,
                               force_criterion_ev_ang, geometry_note,
                               already_relaxed, ladder_relaxation,
                               relaxation_stage,
                               (config or {}).get("stage"))
    return SpectraResults(
        schema_version=SCHEMA_VERSION,
        engine=str(engine),
        engine_version=str(engine_version),
        molbuilder_version=str(molbuilder_version),
        # THE CLOCK every record of a run is stamped with (`runrecord.stamp`).
        timestamp=(timestamp or stamp()),
        structure=(dict(structure) if structure is not None else None),
        # LISTED BY USER INDEX, each atom's engine index the deck's order
        # (`model/overview.md` § 2.2b, F2: a result for the user).
        atom_index_map=AtomIndexMap.of_engine_record(
            permutation, n).as_listed_by_user().to_dict(),
        n_atoms_total=n,
        free_atom_idxs=free_atom_idxs,
        frozen_atom_idxs=frozen_atom_idxs,
        equilibrium_scf_eh=None,
        equilibrium_mo_energies_eh=None,
        equilibrium_homo_idx=None,
        modes=modes,
        selected_mode_idxs_1based=[],
        config=dict(config or {}),
        methods_text=methods_text,
        bibliography_keys=extract_citation_keys(methods_text),
        # The frequencies are this analysis's whole answer; the strengths
        # and the probe were never asked of it, and the flags say so
        # (`engines/vibration.md` § 4.9) rather than reporting them done.
        # The relaxation was asked when the box was unticked -- the run's
        # `relax` call's record is what says so here.
        phase_frequencies=PHASE_COMPLETE,
        phase_raman=PHASE_NOT_REQUESTED,
        phase_ir=PHASE_NOT_REQUESTED,
        phase_es=PHASE_NOT_REQUESTED,
        phase_relaxation=(PHASE_COMPLETE if ladder_relaxation is not None
                          else PHASE_NOT_REQUESTED),
        relaxation=relaxation,
        thermo=thermo,
        removed_motions=removed_motions_of(patterns),
        hessian_scope=("free" if held_b else "all"),
        n_atoms_in_hessian=len(free_b),
        hessian_density_fit=None,
        ir_route=ROUTE_NONE,
        raman_route=ROUTE_NONE,
        equilibrium_elements=elements_in,
        equilibrium_positions_ang=np.asarray(positions_in, dtype=float),
        # THE MASSES THE ANALYSIS WEIGHTED BY, beside the geometry
        # (`engines/vibration.md` § 6.2, I3): what the deck stated.
        equilibrium_masses_amu=np.asarray(masses_in, dtype=float),
        engine_metadata=dict(engine_metadata or {}),
        hessian_eh_per_bohr2=force_constants,
    )


def nonstationary_remedy(relaxation_stage: Optional[str],
                         stage: Optional[str] = None) -> str:
    """THE remedy for a reference geometry that is not a stationary point
    (`engines/vibration.md` § 2.2, § 5.5, § 5.8) — one text, written by
    `prep`, by the SIESTA finish into the result, and by the PySCF deck's
    gradient check, so the three cannot advise differently for one fact.

    ``relaxation_stage`` is the stage whose run relaxed the geometry, or
    ``None`` when the person stated it relaxed: then "relax first" is the
    calculation's own relaxation -- on whichever engine, on when
    `already_relaxed` is unticked.  ``stage`` is the stage whose force
    constants were judged: where it is not ``relaxation_stage``, it took
    that relaxation over (a displacement sweep's later stage,
    `engines/vibration.md` § 5.9), and takes a new one by its own launch."""
    if relaxation_stage:
        # THE RUN RELAXED FIRST and still ended off a stationary point: the
        # relaxation needs more steps, from the state saved before the
        # launch (a launched stage is not prepared again, `job-system.md`,
        # *How the checkpoint supports you*), or every call of the run
        # again from the structure (`--cold`; `engines/vibration.md`
        # § 5.11, part 5).  THE LAUNCH AS A TEXT READ LATER SAYS IT
        # (`identity.launch_as_typed`): this remedy is written into a
        # result and read wherever it was copied, so it names no folder
        # (W52).  The words are `identity`'s, imported the module's two
        # ways: this runs beside the job too, in the finish's
        # `_stationarity`.
        s = str(relaxation_stage)
        if stage and stage != s:
            # TAKEN OVER from `s` (a displacement sweep's later stage,
            # `engines/vibration.md` § 5.9): `s` relaxes again, and this
            # stage takes the new relaxation -- its next first launch by
            # default, or launched again naming that run.
            return (f"`{stage}` took this relaxation over from `{s}`.  If "
                    f"`{s}` was launched, go back to "
                    f"{launched_way_back(s)}{_RESTORE} -- every run made "
                    f"since, `{stage}`'s too, is left behind; then give "
                    f"`{s}` more relaxation steps (`relax_steps`, Task "
                    f"setup's stage table or {TASK_FILE}), prepare its group "
                    f"again and launch it, and `{stage}`'s first launch "
                    f"takes the new relaxation.  Or launch `{s}` again "
                    f"cold -- `{launch_as_typed(s)} --cold` "
                    f"{LAUNCH_MODE_NOTE} -- every call of its run again, "
                    f"then launch `{stage}` again with `--from` naming that "
                    f"run of `{s}`.")
        return (f"If this stage was launched, first go back to "
                f"{LAUNCHED_WAY_BACK}{_RESTORE}; then give `{s}` more "
                f"relaxation steps (`relax_steps`, Task setup's stage table "
                f"or {TASK_FILE}), prepare its group again and launch it -- "
                f"its run relaxes first; or launch it again cold -- "
                f"`{launch_as_typed(s)} --cold` {LAUNCH_MODE_NOTE} -- "
                f"every call of the run again, the relaxation from the "
                f"structure at the steps it has.")
    return (f"Relax first -- if this stage was launched, first go back to "
            f"{LAUNCHED_WAY_BACK}{_RESTORE}; then untick `already_relaxed` "
            f"(Task setup, or {TASK_FILE}) so the calculation relaxes first, "
            f"or relax "
            f"elsewhere at this level of theory and hand the result over -- "
            f"or keep this run knowing that.")


#: How a saved state is restored -- the words both remedies say, a text read
#: later naming no folder.  A launched stage is not prepared again
#: (`job-system.md` § 5.0), and a preview of one has not been launched: so
#: the restore is said conditionally.
_RESTORE = f" ({checkpoint_words()})"


def _stationarity(reference_forces_ev_ang, n: int, free: Sequence[int],
                  criterion_ev_ang: Optional[float], geometry_note: str,
                  already_relaxed: bool,
                  ladder_relaxation: Optional[Mapping[str, Any]],
                  relaxation_stage: Optional[str],
                  stage: Optional[str]) -> dict:
    """The result's ``relaxation`` block: the forces at the block's geometry
    judged against the criterion (R5 -- the largest absolute Cartesian
    COMPONENT over the free atoms, the convention the PySCF deck judges its
    own by, `engines/vibration.md` § 4.3), the person's statement as made,
    and the relaxing stage's step count when one ran first."""
    warning = geometry_note or ("the second derivatives are taken at the "
                                "geometry given, which is taken as the "
                                "stationary point")
    max_free_eh = max_all_eh = None
    converged = None
    if reference_forces_ev_ang is not None:
        f_ref = np.asarray(reference_forces_ev_ang, dtype=float)
        if f_ref.shape != (n, 3):
            raise ValueError(
                f"the reference forces describe "
                f"{f_ref.shape[0] if f_ref.ndim else '?'} atoms; the "
                f"structure has {n}")
        max_free_ev = float(np.max(np.abs(f_ref[list(free)])))
        max_all_ev = float(np.max(np.abs(f_ref)))
        max_free_eh = max_free_ev / HARTREE_BOHR_EV_ANGSTROM_ASE
        max_all_eh = max_all_ev / HARTREE_BOHR_EV_ANGSTROM_ASE
        if criterion_ev_ang is not None:
            converged = bool(max_free_ev <= float(criterion_ev_ang))
            if converged:
                warning += (f".  The forces at the reference geometry were "
                            f"read back: the largest on the free atoms is "
                            f"{max_free_ev:.4f} eV/Å, within this "
                            f"calculation's relaxation tolerance "
                            f"(relax_force_tol) of "
                            f"{float(criterion_ev_ang):g} eV/Å")
            else:
                warning = (f"the reference geometry is not a stationary point "
                           f"at this level of theory: the largest force on the "
                           f"free atoms is {max_free_ev:.4f} eV/Å against this "
                           f"calculation's relaxation tolerance "
                           f"(relax_force_tol) of "
                           f"{float(criterion_ev_ang):g} eV/Å.  The "
                           f"frequencies are the curvature at this point, not "
                           f"at the minimum, and will be off.  "
                           # the route is the record's presence; a
                           # record always names its stage (the vibration
                           # block refuses one that does not)
                           + nonstationary_remedy(
                               relaxation_stage if isinstance(
                                   ladder_relaxation, Mapping) else None,
                               stage=stage))
    ladder = ladder_relaxation if isinstance(ladder_relaxation, Mapping) else None
    return relaxation_block(
        enabled=ladder is not None, already_relaxed=already_relaxed,
        n_steps=(int(ladder.get("n_steps") or 0) if ladder else 0),
        # THE RELAXING STAGE'S RECORD, WHOLE (`engines/vibration.md`
        # § 6.10, part 1) -- what the relaxation reached, as its reader states
        # it, not a step count alone.
        record=(dict(ladder) if ladder else None),
        max_force_eh_bohr=max_free_eh, max_force_all_atoms_eh_bohr=max_all_eh,
        converged=converged, warning=warning)


__all__ = ["vibrational_analysis", "nonstationary_remedy"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.atom_permutation",
                "molbuilder.constants",
                "molbuilder.identity",
                "molbuilder.runfiles",
                "molbuilder.spectra.methods",
                "molbuilder.runrecord",
                "molbuilder.spectra.normal_modes",
                "molbuilder.spectra.results",
                "molbuilder.vibration")
