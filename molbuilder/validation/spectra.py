"""The spectra render gate -- the science checks a vibration deck runs.

The vibration kind's own module (`execution/architecture.md` § 3.3): its
checks are written per engine, and :func:`validate_vibration_kind` is the
part the kind table names (``validator``), run by the settings gate on
every deck of the kind (`validation.validate`).
"""

from __future__ import annotations

from typing import List, Optional

from ..issues import Issue
from ..structure import Structure, atom_words
from ..units import UNIT_ON_A_PAGE

#: THE UNITS THESE CHECKS SAY NUMBERS IN, each as a page shows it -- the one
#: spelling (`units.UNIT_ON_A_PAGE`).
_WAVENUMBER_UNIT = UNIT_ON_A_PAGE["cm-1"]
_FORCE_UNIT = UNIT_ON_A_PAGE["eV/angstrom"]


def _sentence(text: str) -> str:
    """``text`` opening a sentence: its first letter capital, the rest as
    written (``str.capitalize`` lowercases the rest -- *Raman* included)."""
    return text[:1].upper() + text[1:]


def spectra_render_checks(struct: Structure, cfg, *,
                          stated) -> List[Issue]:
    """PySCF SCIENTIFIC advisories — THE render gate for a vibration
    deck (grid / the mode selection / the frozen set / what the asked
    phases cost).  The charge and the spin are the electronic state's one
    family, asked from `validate` for every kind.

    Called from ``validation/__init__.py``'s vibration arm, over the
    deck's config view -- an ADAPTER over PySCFConfig, so ``cfg`` is
    duck-typed to the spectra vocabulary.  ``stated`` the settings whose
    value the person stated (`validation.validate`)."""
    from ..template import setting_label
    issues: List[Issue] = []

    # A RUN THAT CANNOT BE IS REFUSED ALONE (`engines/vibration.md` § 3.3),
    # as SIESTA's checks refuse it (:func:`siesta_vibration_checks`): held
    # indices outside the structure, or every atom held, before any finding
    # describes the run it refuses -- its frozen set, its cost, its modes.
    if cfg.frozen_indices:
        n = struct.n_atoms if hasattr(struct, "n_atoms") else None
        if n is None:
            # Duck-typed: fall back to len(elements).
            try:
                n = len(struct.elements)
            except Exception:
                n = None
        if n is not None:
            refused = (_held_outside(cfg.frozen_indices, n)
                       or _every_atom_held(cfg.frozen_indices, n))
            if refused:
                return refused

    # -- PySCF-specific scientific advisories ------------------

    # Grid level with a hybrid functional.  PySCF's
    # default grid level is 3 ("screening"); level 4 is the
    # production minimum for hybrids.  Below that the XC numerical
    # integration noise dominates the Hessian and gives garbage
    # frequencies (~5-20 cm⁻¹ wander).  ONE shared gate/body with the
    # PySCF validator -- the
    # "spectra" context selects the frequency-error rationale.
    from .pyscf import check_dft_grid_level
    issues.extend(check_dft_grid_level(cfg, context="spectra"))

    # The charge, the spin and the method are NOT judged here: they are the
    # electronic state's, and `validate` asks its one family once for every
    # engine and kind (`validation.chemistry.check_electronic_state`,
    # `science/chemistry-correctness.md` § 2a).

    # The mode selector (:func:`selector_issues`): an empty explicit list is
    # a run that computes no orbital-energy data though the person asked for
    # some.
    _none_means = "No per-mode orbital-energy data will be computed."
    issues.extend(selector_issues(cfg, none_means=_none_means))
    issues.extend(raman_issues(cfg, engine="pyscf"))

    # Large-system cost advisory.  The Hessian cost scales like
    # N_free² and the Raman finite-difference step adds 6·N_free + 1
    # SCFs.  For ~30+ free atoms this can dominate the run; if
    # the user has metal-slab-or-similar anchors they should
    # consider freezing them.
    try:
        n_atoms = (struct.n_atoms
                   if hasattr(struct, "n_atoms")
                   else len(struct.elements))
    except Exception:
        n_atoms = None
    if n_atoms is not None:
        # FROZEN ATOMS ARE INDICES: the region store holds indices, and
        # that is what the deck writes into the constraints file.
        # A COST CLAIM IS A MEASUREMENT (science/normal-modes.md R8).  With
        # atoms held, the deck takes second derivatives for the free atoms
        # only (PySCF's atmlst reaches the coupled-perturbed solve) and runs
        # the Raman and finite-difference infrared loops over them only; the
        # held atoms still enter through the SCF, which stays a whole-system
        # SCF.  The measured numbers are in the design's § 10.
        n_free_estimate = max(0, n_atoms - len(cfg.frozen_indices))
        if n_free_estimate > 30 and not cfg.frozen_indices:
            issues.append(Issue(
                severity="warn",
                message=(
                    f"This structure has {n_atoms} atoms, none of them "
                    f"frozen.  Second derivatives and the Raman "
                    f"finite-difference loop (6 displaced SCFs per free "
                    f"atom) are taken for the free atoms only, so freezing "
                    f"a slab, surface or other anchor you do not need to "
                    f"vibrate scales both down in proportion; each SCF "
                    f"still covers the whole system.  Ignore this if the "
                    f"whole system needs to vibrate."
                ),
                where="structure.regions",
            ))
        # INFRARED WITH ATOMS HELD is the finite-difference dipole route --
        # the analytic one takes the whole Hessian -- so its cost is said
        # where Compute IR, on by default, is the only strength asked
        # (`engines/vibration.md` § 3.1, § 4.6; the route's one decider,
        # `spectra.pyscf_vibration.dipole_derivatives`, which the script
        # asks).  With Raman on it rides that sweep.
        if (cfg.frozen_indices and n_free_estimate
                and bool(getattr(cfg, "compute_ir", False))
                and not bool(getattr(cfg, "compute_raman", False))):
            issues.append(Issue(
                severity="info",
                message=(
                    f"With atoms held, the infrared is taken from the dipole "
                    f"at small pushes of each free atom: "
                    f"{6 * n_free_estimate} extra SCFs (6 per free atom), "
                    f"each covering the whole system, beside the Hessian.  "
                    f"Turn {setting_label('compute_ir')} off for the "
                    f"frequencies alone."),
                where="config.compute_ir",
            ))
        # WHAT RAMAN AND THE ORBITAL PROBE COST, said when they are asked
        # (`engines/vibration.md` § 3.3: "the cost of what was ticked") --
        # the deck's own loops, counted as it runs them.
        if n_free_estimate and bool(getattr(cfg, "compute_raman", False)):
            issues.append(Issue(
                severity="info",
                message=(
                    f"Raman: {6 * n_free_estimate + 1} extra SCFs (6 per "
                    f"free atom, and one at the equilibrium for its "
                    f"polarizability), each covering the whole system, with a "
                    f"polarizability response calculation at each and no "
                    f"density fitting"
                    + ("; the infrared comes from the same sweep."
                       if bool(getattr(cfg, "compute_ir", False)) else ".")),
                where="config.compute_raman",
            ))
        _probe = str(getattr(cfg, "es_mode_selection", "skip"))
        if _probe in ("all", "explicit"):
            from ..spectra.selection import listed_modes
            from ..vibration import modes_words
            try:
                _n_modes = modes_of(struct, "pyscf")[2]
                # THE MODES AN EXPLICIT LIST NAMES, as the run probes them,
                # by the one count the run's selector asks
                # (`selection.listed_modes`, of R2's count): a number that
                # names no mode is dropped by the run (§ 4.8), so it is
                # named here, and a list left naming none is warned.
                _named, _unnamed = (listed_modes(cfg.explicit_modes, _n_modes)
                                    if _probe == "explicit" else ([], []))
                _picked = len(_named) if _probe == "explicit" else _n_modes
            except ValueError:
                _picked = None   # refused by the selector's own check
                _unnamed = []
            if _unnamed:
                _reports = (f"it reports {_n_modes} mode"
                            f"{'' if _n_modes == 1 else 's'}"
                            + (f", numbered 1 to {_n_modes}" if _n_modes > 1
                               else ", numbered 1" if _n_modes else ""))
                issues.append(Issue(
                    severity="warn",
                    message=(
                        f"The probe's list names {modes_words(_unnamed)}, "
                        f"which this run does not have: {_reports}.  "
                        + (f"{modes_words(_unnamed)[:1].upper()}"
                           f"{modes_words(_unnamed)[1:]} "
                           f"{'is' if len(_unnamed) == 1 else 'are'} left "
                           f"out; the probe runs for "
                           f"{modes_words(_named)}."
                           if _named else
                           f"{_none_means}  "
                           + (f"List mode numbers from 1 to {_n_modes}"
                              if _n_modes > 1 else "List mode 1")
                           + ", or switch the selector to \"skip\" or "
                             "\"all\".")),
                    where="config.es_explicit_indices",
                ))
            # ONE SCF FEWER THAN THE NODES A MODE: node 0 is the equilibrium
            # SCF the run already has (`engines/vibration.md` § 4.8).
            _each = int(cfg.probe_nodes) - 1
            if _picked:
                issues.append(Issue(
                    severity="info",
                    message=(
                        f"Orbital energies along a mode, at "
                        f"{int(cfg.probe_nodes)} nodes of each mode's thermal "
                        f"state at {float(cfg.probe_temperature_K):g} K: "
                        + (f"{_each * _picked} extra SCFs ({_each} per mode "
                           f"listed, of the {_n_modes} the run reports)"
                           if _probe == "explicit" else
                           f"up to {_each * _picked} extra SCFs ({_each} per "
                           f"mode"
                           + (" within the window" if (
                               getattr(cfg, "freq_min_cm1", None) is not None
                               or getattr(cfg, "freq_max_cm1", None)
                               is not None) else "")
                           + f", {_picked} modes in all)")
                        + ", each covering the whole system."),
                    where="config.es_mode_selection",
                ))

    # WHAT SURVIVES THE FREEZE, from the one derivation (science/normal-modes.md
    # R1, R7).  Holding atoms removes the whole-body motions that would move
    # them and leaves the rest -- a turn about the line through two held
    # atoms, three turns about a single held atom -- and those leftovers are
    # not vibrations.  The deck projects them out before diagonalising, so
    # nothing here is a warning: it is the count the person will see missing
    # from 3 N_free, said before the run is paid for.
    _frozen_idx = struct.held_atoms(for_spectrum=True)
    if _frozen_idx and getattr(struct, "positions", None) is not None:
        # ON THE AXES THE DECK COMPUTES ON -- PySCF's, a cluster's
        # (`cell.engine_axis_kinds`, plan § 5w K8).
        issues.extend(_whole_body_note(struct, "pyscf"))

    # A SETTING THAT ENTERS NOTHING IS NOT LEFT SILENT (engines/vibration.md
    # § 3.1; user, 2026-09-28).  The pressure enters only the free molecule's
    # gas-phase translation; with atoms held the thermochemistry is the
    # vibrational sums alone and records no pressure (§ 4.7).  A value
    # the person stated (``stated``, `validation.validate`) is said to do
    # nothing -- warned, not hidden, so the form's shape does not follow the
    # structure; one nobody chose is nobody's statement, whatever it holds.
    _p_set = getattr(cfg, "pressure_atm", None)
    if _frozen_idx and _p_set is not None and "pressure_atm" in stated:
        issues.append(Issue(
            severity="warn",
            message=(
                f"pressure_atm = {float(_p_set):g} atm has no effect here: "
                f"atoms are held, so the thermochemistry is the vibrational "
                f"contributions alone, and a pressure enters only a free "
                f"molecule's gas-phase translation.  The result records no "
                f"pressure."
            ),
            where="config.pressure_atm",
        ))


    # A STRUCTURE THAT REPEATS IS COMPUTED AS A CLUSTER, AND SAID SO -- a note,
    # not a refusal (user, 2026-09-29: "why should it be a refusal? just note
    # that periodicity will not be respected in pySCF").  gto.M builds a
    # molecule in free space, and the script's harmonic analysis removes the
    # motions of that free cluster (it passes isolated kinds to
    # `vibrational_modes`), so the calculation agrees with itself; what it
    # does not do is respect the cell, and the engine's one check,
    # `cell.periodic_in_gas_phase` (`validation/pyscf.py`), says that for every
    # PySCF calculation, a vibration among them.

    # Boundary-condition guards (the three-stage contract): sidecar ->
    # form (cfg) -> script must be explicit, consistent, fully respected.
    # The script render itself emits cfg.frozen_indices verbatim (no
    # silent merge); the set travels with the structure (`web/spectra.md`
    # § 8) and the deck's view lifts it from there.

    # THE FROZEN SET, SAID OUT LOUD (user ruling 2026-08-21: which atoms
    # to freeze is the user's own call -- honored, never second-guessed
    # -- and what the freeze MEANS must be explicit).  INFO, not a warn:
    # nothing is wrong; the reader is told the regime before paying for
    # the run.  The Methods paragraph restates it beside the results.
    frozen_now = sorted(int(i) for i in (cfg.frozen_indices or []))
    if frozen_now:
        # NAMED IN THE USER ORDER -- a viewer's structure may be an engine's
        # (`model/atom-index.md` § 4, `Structure.atoms_named`).
        named = (struct.atoms_named(frozen_now)
                 if hasattr(struct, "atoms_named") else atom_words(frozen_now))
        issues.append(Issue(
            severity="info",
            message=(
                f"{held_words(struct)}: {named}.  The deck's relaxation, "
                f"when it runs, holds them "
                f"fixed (geomeTRIC $freeze; with "
                f"{setting_label('already_relaxed')} on there is no "
                f"relaxation), and the Hessian is taken over the free "
                f"atoms only.  "
                f"Frequencies will be those of the free atoms moving in "
                f"the static field of the fixed ones; thermochemistry "
                f"is vibrational-only."
            ),
            where="structure.regions",
        ))

    # THE STRUCTURE'S OWN EVIDENCE beside the statement (vibration.md § 2.2):
    # the record a finished relaxation left on the pair, judged against
    # this calculation's `geom_gmax` -- in eV/Å, the record's unit -- and
    # its engine (no recorded contract exists for PySCF decks yet, so the
    # level of theory is compared by engine alone).
    from ..constants import HARTREE_BOHR_EV_ANGSTROM_ASE as _EV_ANG_PER_EH_BOHR
    from .sidecar import check_relaxation_record
    _gmax = getattr(cfg, "geom_gmax", None)
    issues.extend(check_relaxation_record(
        struct, calculation="vibration", engine="pyscf",
        already_relaxed=bool(getattr(cfg, "already_relaxed", False)),
        force_tolerance_ev_ang=(float(_gmax) * _EV_ANG_PER_EH_BOHR
                                if _gmax is not None else None)))


    # --- The solvation matrix (category 2; PROBED live against pyscf
    # 2.13 on 2026-08-21).  PySCF's PCM carries the analytic gradient and
    # the analytic Hessian (RKS and UKS, with and without density
    # fitting), which solves under equilibrium solvation and adds the
    # solvent's own term (`with_solvent.hess`).  The deck's OTHER routes
    # are built without it -- the held-atom Hessian (`hess_elec(atmlst=)`
    # + `hess_nuc`), the analytic IR block and Raman's polarizability loop
    # -- so PCM reaches one route whole, and the others run with the
    # solvated SCF and without the solvent's response, said as a warning
    # (`engines/vibration.md` § 4.6).
    from ..pyscf.scf_setup import solvent_of
    _solv = solvent_of(cfg)
    if _solv:
        # Only for a name the dielectric table knows: the engine
        # validator refused unknown names, and a regime note about a
        # run that will not happen would be double-speak.
        from ..pyscf.scf_setup import SOLVENTS as _SOLV_TABLE, solvent_left_out
        _asked = solvent_left_out(cfg)
        _routes = [r for r, _off in _asked]
        if _routes and _solv in _SOLV_TABLE:
            # PCM REACHES ONE ROUTE (`engines/vibration.md` § 4.6): said,
            # and the run goes as set -- every SCF of it solvated, the
            # routes asked for without the solvent's response (the user,
            # 2026-11-18: "None of these things should stop any
            # calculation").  For a name the dielectric table knows: an
            # unknown one is the engine validator's refusal already.
            issues.append(Issue(
                severity="warn",
                message=(
                    f"the solvent ({_solv}, PCM) is included in full only "
                    f"in the frequencies of a structure with no atoms "
                    f"held, with IR and Raman off.  Every SCF here runs "
                    f"in the solvent, but what this calculation also asks "
                    f"for is computed without the solvent's response to "
                    f"the atoms moving: {'; '.join(_routes)}.  "
                    f"{_sentence(', '.join(off for _r, off in _asked))}"
                    f" -- or remove the solvent -- for results that "
                    f"include it in full."),
                where="config.solvent",
            ))
        elif _solv in _SOLV_TABLE:
            issues.append(Issue(
                severity="info",
                message=(
                    f"PCM solvation ({_solv}): the relaxation and the "
                    f"Hessian run under one solvated Hamiltonian -- the "
                    f"Hessian adds the solvent's own response "
                    f"(with_solvent.hess).  The numbers use the "
                    f"EQUILIBRIUM-solvation approximation: the continuum "
                    f"relaxes fully at every displaced geometry, so fast "
                    f"non-equilibrium solvent response is not in the "
                    f"line shapes.  Tomasi, Mennucci & Cammi, Chem. Rev. "
                    f"105, 2999 (2005) [Tomasi2005]; Cances, Mennucci & "
                    f"Tomasi, J. Chem. Phys. 107, 3032 (1997) "
                    f"[Cances1997]."),
                where="config.solvent",
            ))

    # A METHOD WITH NO SOLVENT enters nothing: the catalogue says so, its
    # `active_when` waiting on a solvent being set (engines/template.md § 6.2a)
    # -- the settings gate says it once, for every kind.

    # --- symmetry: honoured where the deck can (engines/vibration.md § 4.2)
    # A geometry step leaves the point group, so the relaxation runs without
    # it, as every displaced point does; the equilibrium SCF on the CPU runs
    # with it, and the Hessian where it is taken from that SCF -- said, never
    # refused (the user, 2026-12-04: "Relax without, Hessian with"; "Fix the
    # words").
    if bool(getattr(cfg, "symmetry", False)) and not bool(
            getattr(cfg, "already_relaxed", False)):
        issues.append(Issue(
            severity="info",
            message=(
                "symmetry = true: the relaxation runs without the point "
                "group, since a geometry step leaves it; the equilibrium SCF "
                "on the CPU runs with it, in the group PySCF finds at the "
                "relaxed geometry, and so does the Hessian where it is taken "
                "from that SCF."),
            where="config.symmetry",
        ))

    # on_nonconvergence policy (pyscf.md § 3): taking a relaxation that
    # did not converge is a legitimate survey-mode choice, but on a
    # VIBRATION run every downstream quantity -- frequencies, intensities,
    # thermochemistry -- is the curvature at the geometry it reached.
    _pol = str(getattr(cfg, "on_nonconvergence", "halt") or "halt").lower()
    if _pol == "proceed":
        issues.append(Issue(
            severity="warn",
            message=(
                "on_nonconvergence = 'proceed': a relaxation that does not "
                "meet geomeTRIC's criteria in geom_max_steps is kept where "
                "it stopped, and frequencies computed on a not-quite-relaxed "
                "geometry commonly show spurious imaginary modes and shifted "
                "band positions.  Legitimate for a survey; for publishable "
                "spectra use 'halt' (or 'continue' with "
                "geom_continue_retries).  When it fires, the result says so "
                "in the relaxation's warning, beside relaxation.converged -- "
                "the judged force against geom_gmax."),
            where="config.on_nonconvergence",
        ))

    return issues


def siesta_vibration_checks(struct: Structure, cfg, *, state,
                            design: Optional[Structure] = None
                            ) -> List[Issue]:
    """The vibration kind's science on SIESTA -- the force-constant run.

    What holds on both engines is said once here and in
    `spectra_render_checks` by the same words: held atoms that are none of
    the structure's, or every atom held, refused; how many whole-body
    motions survive the freeze, from the one derivation; and the
    structure's own relaxation record read against this calculation.  What
    is this route's own: the two states of the person's box -- unticked the run's relaxation phase runs
    first, ticked the force constants are taken at the geometry as given
    and the run's analysis measures it (`engines/vibration.md` § 2.2, § 5.8,
    `engines/vibration-siesta-run.md`).
    """
    from ..template import setting_label
    issues: List[Issue] = []
    n = int(struct.n_atoms)
    held = struct.held_atoms(for_spectrum=True)
    refused = _held_outside(held, n) or _every_atom_held(held, n)
    if refused:
        return refused
    n_free = n - len(held)
    if held:
        issues.extend(_whole_body_note(struct, "siesta"))
        issues.append(Issue(
            severity="info",
            message=(
                f"{held_words(struct)}: {struct.atoms_named(held)}.  They "
                f"sit "
                f"in Geometry.Constraints outside the FC.First..FC.Last "
                f"range, so no force constant is taken with respect to "
                f"them and the run nudges the {n_free} free atom(s) only "
                f"(6 force evaluations per free atom, each a whole-system "
                f"SCF).  Frequencies are those of the free atoms moving in "
                f"the static field of the held ones; thermochemistry is "
                f"vibrational-only.  With {setting_label('compute_ir')} on, "
                f"every atom's "
                f"Hirshfeld and Voronoi charge is recorded at every nudge, "
                f"so the spectrum viewer gives the free atoms' infrared; "
                f"with {setting_label('compute_raman')} on, Raman comes "
                f"from the optical calls at the modes "
                f"{setting_label('raman_modes')} picks."),
            where="structure.regions"))
    # THE RELAXATION IS THE PERSON'S EXPLICIT CHOICE (`engines/vibration.md`
    # § 2.2, § 5.8), made with one box.  Unticked, the run relaxes first --
    # its relaxation call before the force constants, to this template's own
    # tolerance (`engines/vibration-siesta-run.md`) -- and the finding says so.
    # Ticked, nothing relaxes, and the finding is a WARNING in plain words: off
    # a stationary point the frequencies will be off; the run's analysis
    # measures
    # the reference-step forces against the same tolerance and says whether the
    # statement held.  Never a refusal: the statement is the person's to make.
    _tol = getattr(cfg, "relax_force_tol", None)
    _tol_text = (f"{float(_tol):g} {_FORCE_UNIT}" if _tol is not None
                 else "the template's relax_force_tol")
    relaxed = setting_label("already_relaxed")
    if not bool(getattr(cfg, "already_relaxed", False)):
        issues.append(Issue(
            severity="info",
            message=(
                f"{relaxed} is off, so the run "
                f"relaxes the structure first: its relaxation phase runs before the "
                f"force constants, to this calculation's own force "
                f"tolerance ({_tol_text}, the relaxation settings on this "
                f"form), and the force constants are taken at the relaxed "
                f"geometry."),
            where="config.already_relaxed"))
    else:
        issues.append(Issue(
            severity="warn",
            message=(
                f"{relaxed} is on, so nothing here "
                f"relaxes the structure: the force constants are taken at "
                f"the geometry as given.  If it is not relaxed "
                f"at this level of theory -- another code, another basis, a "
                f"looser tolerance -- the frequencies will be off, the low "
                f"ones most.  The job measures the forces SIESTA "
                f"evaluates at that geometry (its FC step 0) against this "
                f"calculation's force tolerance ({_tol_text}) and reports "
                f"the verdict with the modes."),
            where="config.already_relaxed"))
    # THE STRUCTURE'S OWN EVIDENCE beside the statement (vibration.md § 2.2):
    # the record a finished relaxation left on the pair, judged against
    # THIS calculation's tolerance and level of theory.
    from ..parse.contract import contract_fields_of
    from .sidecar import check_relaxation_record
    # The electronic state is part of the level of theory the record is
    # compared against, RESOLVED (ES7): a frequency at a geometry relaxed
    # for another charge or spin is usually a mistake -- the gate's, ``None``
    # where a label names no element.
    # Against the FILE's coordinates (`design`), not the placed subject: a
    # placement is a rigid shift the record never saw (`validate`, ``design``).
    issues.extend(check_relaxation_record(
        design if design is not None else struct, calculation="vibration",
        engine="siesta",
        already_relaxed=bool(getattr(cfg, "already_relaxed", False)),
        force_tolerance_ev_ang=(float(_tol) if _tol is not None else None),
        level=contract_fields_of(cfg, state=state,
                                 axis_kind=struct.axis_kind,
                                 kind="vibration")))
    # RAMAN FOR (§ 3.1): the range's ends, when one is asked.
    issues.extend(raman_issues(cfg, engine="siesta"))
    issues.extend(_held_count_raman_note(cfg, state))
    return issues


def _held_count_raman_note(cfg, state) -> List[Issue]:
    """A HELD SPIN COUNT UNDER RAMAN (`engines/vibration.md` § 5.8;
    `engines/vibration-raman.md` § 2, *A held spin count*): SIESTA's
    optical calculation fills both spin channels against one Fermi level,
    which a held count (`Spin.Fix`) leaves unset, so the Raman strengths
    may count a wrong orbital as filled.  A warning, never a refusal: the
    count is the person's.  The state is the gate's, ``None`` where a label
    names no element."""
    if not bool(getattr(cfg, "compute_raman", False)) or state is None:
        return []
    if state.spin_treatment.value != "unrestricted" or state.pinned is None:
        return []
    from ..electronic_state import FREE
    from ..template import catalogue, choice_words, one, setting_label
    count = setting_label("unpaired_electrons")
    free = choice_words(one(catalogue(), "unpaired_electrons"), FREE)
    return [Issue(
        severity="warn",
        message=(
            f"{count} is set to {state.pinned} with "
            f"{setting_label('compute_raman')} on.  With a fixed number of "
            f"unpaired electrons, SIESTA's Raman step can mistake which "
            f"orbitals hold electrons, so the Raman peak heights may be "
            f"wrong.  The frequencies, the mode shapes and the IR are fine.  "
            f"For Raman, set {count} to {free} instead, and after the run "
            f"search SIESTA's output for \"spin moment\": if it is "
            f"{state.pinned}, every result is fine; if not, go back to "
            f"{state.pinned} and do not trust the Raman peak heights."),
        where="config.unpaired_electrons")]


def selector_issues(cfg, *, none_means: str) -> List[Issue]:
    """THE PROBE'S MODE SELECTOR'S CHECKS, PySCF's (`engines/vibration.md`
    § 4.8).  The explicit list is read by its one reader (`selection.
    parse_index_list`, 1-based) when the selector is ``explicit`` -- the
    catalogue's "only read when selector = explicit": text it cannot read
    is refused here, before a deck is written from it; an empty list is
    said now, not after the wall time -- ``none_means`` what the run then
    does not compute.  A window outside ``all`` is the generic check's,
    from the items' ``active_when`` (`metadata.check_inactive`)."""
    from ..template import setting_label
    issues: List[Issue] = []
    selector = str(getattr(cfg, "es_mode_selection", ""))
    if selector == "all":
        # THE WINDOW'S TWO ENDS, stated against each other: refused, as
        # Raman's range is (:func:`raman_issues`).
        lo = getattr(cfg, "freq_min_cm1", None)
        hi = getattr(cfg, "freq_max_cm1", None)
        if lo is not None and hi is not None and float(lo) > float(hi):
            issues.append(Issue(
                severity="error",
                message=(f"{setting_label('freq_min_cm1')}, {float(lo):g} "
                         f"{_WAVENUMBER_UNIT}, is above "
                         f"{setting_label('freq_max_cm1')}, "
                         f"{float(hi):g} {_WAVENUMBER_UNIT}: the "
                         f"window's two ends conflict -- swap them, or "
                         f"clear one."),
                where="config.freq_min_cm1"))
        return issues
    if selector != "explicit":
        return issues
    from ..selection import parse_index_list
    text = str(getattr(cfg, "es_explicit_indices", "") or "")
    try:
        listed = parse_index_list(text, first=1)
    except ValueError as e:
        return issues + [Issue(
            severity="error",
            message=(
                f"The explicit mode list {text!r} can't be read: {e}.  "
                f"Write 1-based mode numbers separated by commas, with "
                f"ranges if you like: \"3, 7, 12\" or \"3-7, 12\"."),
            where="config.es_explicit_indices")]
    if not listed:
        issues.append(Issue(
            severity="warn",
            message=(
                f"{setting_label('es_mode_selection')} is set to \"explicit\" "
                f"but no mode "
                f"indices were entered.  {none_means}  Either add at least "
                f"one mode index, or switch the selector to \"skip\" or "
                f"\"all\"."),
            where="config.es_explicit_indices"))
    return issues


def raman_issues(cfg, *, engine: str) -> List[Issue]:
    """RAMAN FOR's checks, on both engines (`engines/vibration.md` § 3.1):
    with Compute Raman on and a frequency range asked, a range with neither
    end is refused -- a range stated nowhere -- and so is one whose minimum
    is above its maximum, two ends that conflict.  On PySCF, whose sweep
    gives every mode at once, a range is said to narrow nothing."""
    if not bool(getattr(cfg, "compute_raman", False)):
        return []
    if str(getattr(cfg, "raman_modes", "all")) != "range":
        return []
    lo = getattr(cfg, "raman_freq_min_cm1", None)
    hi = getattr(cfg, "raman_freq_max_cm1", None)
    from ..template import catalogue, choice_words, setting_label, one
    modes = one(catalogue(), "raman_modes")
    if lo is None and hi is None:
        return [Issue(
            severity="error",
            message=(f"{modes.label} is {choice_words(modes, 'range')} and "
                     f"neither {setting_label('raman_freq_min_cm1')} nor "
                     f"{setting_label('raman_freq_max_cm1')} is given: give "
                     f"one or both ends of the range in "
                     f"{_WAVENUMBER_UNIT}, or choose "
                     f"{choice_words(modes, 'all')} for every mode."),
            where="config.raman_modes")]
    if lo is not None and hi is not None and float(lo) > float(hi):
        return [Issue(
            severity="error",
            message=(f"{setting_label('raman_freq_min_cm1')}, {float(lo):g} "
                     f"{_WAVENUMBER_UNIT}, is "
                     f"above {setting_label('raman_freq_max_cm1')}, {float(hi):g} "
                     f"{_WAVENUMBER_UNIT}: "
                     f"the range's two ends "
                     f"conflict -- swap them, or clear one."),
            where="config.raman_freq_min_cm1")]
    if engine == "pyscf":
        return [Issue(
            severity="info",
            message=("PySCF computes Raman for every mode at once, from its "
                     "polarizability sweep, so the frequency range narrows "
                     "nothing here; on SIESTA it would pick the modes"
                     "."),
            where="config.raman_modes")]
    return []


def _held_outside(indices, n_atoms: int) -> List[Issue]:
    """THE ONE REFUSAL of held indices outside the structure, both engines'
    checks: ``[]`` when every index names one of its
    ``n_atoms`` atoms."""
    n = int(n_atoms)
    bad = [int(i) for i in indices if not 0 <= int(i) < n]
    if not bad:
        return []
    return [Issue(severity="error",
                  message=(f"the frozen atoms name {atom_words(bad)}, outside "
                           f"this structure's {n} atoms -- its indices are "
                           f"0 … {n - 1}."),
                  where="structure.regions")]


def _every_atom_held(held, n_atoms: int) -> List[Issue]:
    """THE ONE REFUSAL of a vibration that holds every atom, both engines'
    checks (`engines/vibration.md` § 3.3, § 5.8): nothing moves, so no mode
    is reported -- a Methods paragraph counting none, and a run that would
    relax, then stop at its Hessian (R6, `science/normal-modes.md` § 6).
    ``[]`` while one atom is free; indices outside the structure are
    :func:`_held_outside`'s, asked first.  Said in the vibration's one
    sentence of it (`spectra.results.every_atom_held_words`), which the
    SIESTA run's analysis's guard says too."""
    from ..spectra.results import every_atom_held_words
    n = int(n_atoms)
    if len({int(i) for i in held if 0 <= int(i) < n}) < n:
        return []
    return [Issue(severity="error", message=every_atom_held_words(n),
                  where="structure.regions")]


def _whole_body_note(struct: Structure, engine: str) -> List[Issue]:
    """THE ONE SENTENCE for the whole-body motions holding atoms leaves,
    both engines' checks, from the one derivation (:func:`modes_of`,
    `science/normal-modes.md` R1, R7): ``[]`` when none is
    left, or when an index lies outside the structure, which
    :func:`_held_outside` says."""
    held = struct.held_atoms(for_spectrum=True)
    try:
        n_free, n_rigid, n_modes = modes_of(struct, engine)
    except ValueError:
        return []
    if not n_rigid:
        return []
    return [Issue(
        severity="info",
        message=(
            f"Holding {len(held)} atom(s) leaves {n_rigid} whole-body "
            f"motion(s) of the free atoms that cost no energy (a turn about "
            f"the held atoms).  They are not vibrations: they are removed "
            f"before diagonalising, so {n_modes} modes will be reported, not "
            f"{3 * n_free}, and the count removed is recorded with the "
            f"results."),
        where="structure.regions")]


def modes_of(struct: Structure, engine: str):
    """``(n_free, n_rigid, n_modes)`` of ``struct`` for ``engine``'s run --
    its held atoms the structure's one read of a vibration's
    (`Structure.held_atoms`), the whole-body motions on the axes the
    engine computes on (`cell.engine_axis_kinds`), the count the rank rule's
    (`normal_modes.mode_count`, `science/normal-modes.md` § 3.1): the one
    count prep's checks, its size line and the Methods text state -- on the
    axes and the box the engine computes on, the reader's one answer
    (`spectra.results.computed_on`), so the count before the run and the
    reader's check of the run's modes are one.  An index outside the
    structure is refused by the one bounds check
    (`atom_permutation.free_atoms`, `checked_indices`: an `AtomIndexError`,
    a :class:`ValueError`)."""
    from ..spectra.normal_modes import mode_count
    from ..spectra.results import computed_on
    kinds, cell = computed_on(engine, struct)
    return mode_count(struct.positions, struct.held_atoms(for_spectrum=True),
                      kinds, cell=cell)


def held_words(struct: Structure) -> str:
    """WHAT A VIBRATION HOLDS, each held label's share
    (`engines/vibration.md` § 2.3a): *N atom(s) held (M frozen_atoms, K
    frozen_for_spectrum)* -- a label that holds none left out
    (`Structure.held_labels_words`), an atom in both counted once in N."""
    return (f"{len(struct.held_atoms(for_spectrum=True))} atom(s) held "
            f"({struct.held_labels_words()})")


# The render-time checks are the module's public door.
def validate_vibration_kind(struct: Structure, cfg, cell, *, engine: str,
                            state, stated, design=None,
                            **_) -> List[Issue]:
    """The vibration kind's science (grid / frozen atoms / what it costs /
    the relaxation record), over the deck's own config view -- the part its
    record in the kind table names (``validator``), run by the settings gate
    on every deck of the kind; the charge and spin are the electronic
    state's one family, asked by ``validate``.  Its checks are written per
    engine (this module is the kind's own, `execution/architecture.md`
    § 3.3), chosen by ``engine``, the config's as the gate found it."""
    if engine == "pyscf":
        from ..pyscf.vibration_deck import VibrationConfigView
        return list(spectra_render_checks(struct,
                                          VibrationConfigView(cfg, struct),
                                          stated=stated))
    if engine == "siesta":
        return list(siesta_vibration_checks(struct, cfg, state=state,
                                            design=design))
    # The kind's science is written per engine, and an engine this dispatch
    # does not name has NO science here -- a gap to refuse, never an empty
    # verdict: an empty list reads as "checked, nothing found" on every
    # surface, which is the silent skip science/validation.md F4 forbids.
    raise TypeError(
        f"the vibration kind has no science for engine {engine!r}: its "
        f"checks are written for pyscf and siesta, and an engine with no "
        f"checks cannot pass this gate as validated")


__all__ = ["validate_vibration_kind", "spectra_render_checks",
           "siesta_vibration_checks", "selector_issues", "raman_issues",
           "modes_of"]


def check_vibration_description(task, ladder, *,
                                refused=frozenset()) -> List[Issue]:
    """A VIBRATION DESCRIPTION'S OWN CHECKS, before any deck is written --
    the kind table's ``description_checks``, run by the description's check
    (`validation.task.preflight`): a *Refine Raman* stage's notes
    (`engines/vibration-raman.md` § 4, item 3).  A stage that takes the first
    stage's force constants over (the kind table's ``carried`` part,
    `kind_table.part_of`; none on an engine that names none) is told each
    level-of-theory setting (`parse.contract.contract_fields_of`) and k-point
    setting it states otherwise than the first stage, compared as a record's
    settings are (`sidecar.same_setting`) -- the modes it takes over were
    computed at the first stage's, so its Raman is not its own model's -- and a
    light's direction it states otherwise -- it would refine another quantity;
    the first stage with the switch on is told it takes nothing over.
    ``ladder`` is the resolved ladder, ``[(stage, config)]``, empty where no
    template is in hand.  Notes, never refusals: the run goes as set.
    ``refused`` is the description check's, unread here -- the switch and the
    settings it compares are no override the setting door refuses."""
    from ..kind_table import part_of
    carried_phases = part_of(str(task.calculation), str(task.engine),
                             "carried")
    if carried_phases is None or not ladder:
        return []
    from ..parse.contract import K_MESH_RECORD_KEYS, contract_fields_of
    from ..siesta.vibration_phases import FC
    from ..template import setting_label, shown
    from .sidecar import same_setting
    switch = setting_label("raman_refine")

    def level(cfg) -> dict:
        # THE MODEL THE MODES WERE COMPUTED AT, and the k-point grid as set:
        # the stages compute one structure, so each deck's grid follows from
        # its setting alike.
        out = contract_fields_of(cfg, kind="vibration")
        out.update({k: getattr(cfg, k) for k in K_MESH_RECORD_KEYS
                    if getattr(cfg, k, None) is not None})
        return out
    (first, cfg0), later = ladder[0], ladder[1:]
    out: List[Issue] = []
    if FC in carried_phases(cfg0):
        out.append(Issue(
            "warn", f"{switch} is on, and `{first}` is the first stage: there "
                    f"is nothing before it to take over, so it computes its "
                    f"own force constants", where="config.raman_refine",
            stage=first))
    model = level(cfg0)
    for name, cfg in later:
        if FC not in carried_phases(cfg):
            continue
        mine = level(cfg)
        for key in sorted(set(model) | set(mine)):
            theirs, own = model.get(key), mine.get(key)
            if (theirs is None) == (own is None) and (
                    own is None or same_setting(theirs, own)):
                continue
            out.append(Issue(
                "warn", f"`{name}` takes `{first}`'s force constants over "
                        f"({switch}) and states {setting_label(key)} = "
                        f"{shown(own)} where `{first}` states "
                        f"{shown(theirs)}: its modes were computed at "
                        f"`{first}`'s, so its Raman is not its own "
                        f"model's", where=f"config.{key}", stage=name))
        if (tuple(getattr(cfg, "optical_direction", ()))
                != tuple(getattr(cfg0, "optical_direction", ()))):
            out.append(Issue(
                "warn", f"`{name}` takes `{first}`'s force constants over "
                        f"({switch}) and states "
                        f"{setting_label('optical_direction')} otherwise: "
                        f"it refines the Raman for another light than "
                        f"`{first}` computed, not the same quantity",
                where="config.optical_direction", stage=name))
    return out
