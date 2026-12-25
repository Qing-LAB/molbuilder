"""The vibration calculation's deck — PySCF, on the framework's seam.

Contract: `engines/vibration.md` + `script-preparation.md` § 4 (the seam
this serves).

WHAT THIS IS.  ``vibration_spec(struct, cfg, names)`` returns the
:class:`~molbuilder.script_emit.DeckSpec` for ``calculation = "vibration"``:
one deck, one run, Phase 0 to Phase 4 (`engines/vibration.md` § 4.1) — the
relaxation first unless the structure is stated relaxed (geomeTRIC straight
into the Hessian, in-process), ONE harmonic analysis for free and held atoms
(the whole-body motions that survive the frozen set projected out before
diagonalising -- the modes' one assembly both routes call,
`spectra.results.result_modes`, imported), IR and Raman as INDEPENDENT
toggles over one displaced-point sweep, the thermochemistry into the
result's ``thermo`` block, the per-mode probe, and the phase-writing
``.spectra.json`` the viewer live-watches.

THE EMITTERS.  The science emitters live in this package
(`vibration_emitters.py`) and this file is their one composer.

THE ADAPTER.  The kind's science and the emitters both read one view, so
a check and the deck it checks cannot disagree about a value
(the kind's validation step).  :class:`VibrationConfigView` feeds the
frozen indices from the STRUCTURE's own label store (the sidecar
three-stage contract, `engines/overview.md` § 3) and everything else
straight through.

THE BLOCKS AUTHORED HERE: the tracked relaxation
(``phase_relaxation`` + step/max-force progress; ``not requested`` from
the first write under ``already_relaxed``, vibration.md § 4.9, with the
post-SCF gradient check that WARNS and never refuses), the thermochemistry (headline at (T, P), the documented
default temperature grid the viewer's G/H/S curves draw, and the regime
word — ``rrho`` for a free molecule, ``vibrational-only`` when atoms are
frozen, `engines/vibration.md` § 4.7), and the infrared-only arm of Phase 3 (the
one sweep, a dipole read per displaced point — far cheaper than Raman's
polarizability).
"""
from __future__ import annotations

from typing import List

from .. import script_emit as _sc
from ..template import setting_label
from ..structure import Structure
from ..constants import ATM_PA
from ..units import UNIT_ON_A_PAGE
from .input import (GEOMETRIC_APPENDS, emit_bundle_imports,
                    emit_constraints_file, emit_gpu_probe, emit_pyscf_threads,
                    emit_run_settings_block, emit_runtime_facts,
                    emit_save_call, emit_script_head, emit_title_by_verdict,
                    emit_words,
                    run_file_expr, ROLE_INITIAL, PYSCF_OPTIMIZED, ROLE_SPECTRA)
from .layout import (POLICY_CONSTANTS, geom_constant, geom_constants,
                     geom_kwargs, keyword_on, policy_constants)
from .script_input import WORDS_NAME

# The science emitters, composed here.
from .vibration_emitters import (
    pyscf_methods_fragment,
    _SITE,
    _VIBRATIONAL_ONLY_HELD,
    _emit_build_mol,
    _emit_constants,
    _emit_displaced_scf_helpers,
    _emit_displacement_sweep,
    _emit_equilibrium_scf,
    _emit_es_loop,
    _emit_final_summary,
    _emit_frozen_mask,
    _emit_gpu_coverage_probe,
    _emit_header_docstring,
    _emit_hessian_block,
    _emit_imports,
    _emit_ir_projection,
    _emit_initial_state,
    _emit_raman_block,
)

#: THE DECK'S NAME, as its spec records it (`DeckSpec.created_by`) and its
#: progress log's header names its writer (`engines/pyscf.md` § 4).
CREATED_BY = "molbuilder vibration deck"


class VibrationConfigView:
    # Public because it is the SHAPE, not an implementation detail: the
    # emitters and the Methods fragment annotate against it.
    """The adapter — see the module header: the one view both the
    emitters and the kind's science read.  What the artifact's ``config``
    records is the described PySCFConfig it adapts (:attr:`config`), not
    the adapter's."""

    def __init__(self, cfg, struct: Structure):
        self._cfg = cfg
        # THE HELD ATOMS, by the structure's one read of a vibration's: both
        # held labels (`Structure.held_atoms`) -- the set its relaxation
        # freezes, its Hessian's frozen mask and its log's header state.
        self.frozen_indices = struct.held_atoms(for_spectrum=True)
        self._struct = struct
        self._state = None

    @property
    def config(self):
        """The described PySCFConfig this view adapts."""
        return self._cfg

    @property
    def state(self):
        """THE ELECTRONIC STATE, resolved once, where the view is asked for
        it (`science/chemistry-correctness.md` § 2a) -- the charge, the count
        and the SCF class the deck writes all come from it.  Lazily, because
        the kind's science reads this view too and must not fail on a label
        naming no element: the state is an electron count, and the label
        check owns that finding."""
        if self._state is None:
            from ..electronic_state import electronic_state
            self._state = electronic_state(self._struct, self._cfg,
                                           kind="vibration")
        return self._state

    @property
    def axis_kind(self):
        """THE AXES THE DECK COMPUTES ON (`model/structure-periodicity.md`
        § 2.1): ``gto.M`` builds a molecule in free space, so a
        cluster's, whatever the structure's -- asked of the one door
        (`cell.engine_axis_kinds`), and read by the deck's count, the
        Methods count and the settings check's note alike."""
        from ..cell import engine_axis_kinds
        return engine_axis_kinds("pyscf", self._struct)

    @property
    def scf_class(self) -> str:
        """``RKS`` / ``UKS`` / ``RHF`` / ``UHF`` -- composed from the state
        (`pyscf/layout.scf_class`), never read off one field."""
        from .layout import scf_class
        return scf_class(self.state)

    def __getattr__(self, name):
        return getattr(self._cfg, name)


def _vib_constants(cfg, names) -> List[str]:
    """The vibration deck's own constants, beside the emitters' ones
    (`vibration_emitters._emit_constants`); its result's name through the
    stage's ``names`` (`input.run_file_expr`)."""
    from ..atom_permutation import AtomIndexMap, free_atoms
    from ..sidecars.spectra import write_spectra_payload
    from ..spectra.results import (ModeElectronicStructure, SpectraResults,
                                   equilibrium_block, finite_or_none,
                                   hessian_scope_of, judged_force,
                                   not_stationary_words, relaxation_block,
                                   result_modes)
    from .. import constants
    from ..spectra.normal_modes import (signed_omega, thermo_block,
                                        thermo_grid, thermo_temperatures,
                                        vibrational_only_thermo)
    from ..spectra.pyscf_vibration import (as_numpy, dipole_derivatives,
                                           equilibrium_structure, homo_index,
                                           mo_window, orbital_match)
    from ..runrecord import stamp
    from ..structure import atom_words
    from ..vibration import (displaced, imaginary_probe_words,
                             mode_over_atoms, node_words, outer_nodes_words,
                             outermost_move_ang, probe_rule, probe_state,
                             projected_on_mode)
    from ..spectra.activity import ir_strength_km_mol
    from ..spectra.selection import listed_modes, select_modes
    from ..trajectory_log.emitter import MolwatchEmitter
    from ..workingcopy_structure import StructureCodec
    from .relax_policy import (criteria_unmet_words, relax,
                               stop_if_past_wall, wall_deadline)
    out = ["",
           "# ---- vibration-kind constants (framework deck) ----",
           f"ALREADY_RELAXED = {bool(cfg.already_relaxed)}",
           "# The relaxation's convergence criteria (the shared geometry",
           "# items; the vibration template defaults them to the tight",
           "# tier -- a frequency deserves a real stationary point).",
           # ONE CONSTANT PER ITEM OF THE GEOMETRY SECTION, read from it
           # (`layout.GEOMETRY_SECTION`), as the relaxation's call is.
           *geom_constants(cfg),
           "# What the relaxation does when geomeTRIC reports its criteria",
           f"# unmet at {geom_constant('geom_max_steps')} (engines/pyscf.md "
           "3): halt, continue",
           "# from the geometry reached, or proceed with it.",
           *policy_constants(cfg),
           f"THERMO_T_K     = {float(cfg.temperature_K)!r}",
           f"THERMO_P_ATM   = {float(cfg.pressure_atm)!r}",
           # Every molbuilder function the deck runs, from the bundle its
           # head put on the path (`engines/pyscf.md` § 3, which also names
           # the head's own thread and GPU set-up) -- each named in
           # `engines/vibration.md` § 4.1, the one list of the vibration's own.
           *emit_bundle_imports(
               StructureCodec, MolwatchEmitter, relax, wall_deadline,
               stop_if_past_wall, criteria_unmet_words, stamp,
               homo_index, mo_window, orbital_match, probe_state, probe_rule,
               mode_over_atoms, displaced, outermost_move_ang,
               outer_nodes_words, node_words, imaginary_probe_words,
               projected_on_mode, atom_words,
               dipole_derivatives, as_numpy, free_atoms, result_modes,
               signed_omega, thermo_temperatures, thermo_grid,
               vibrational_only_thermo,
               equilibrium_structure,
               write_spectra_payload, finite_or_none, select_modes,
               listed_modes,
               ir_strength_km_mol, constants, AtomIndexMap,
               SpectraResults, ModeElectronicStructure,
               equilibrium_block, thermo_block, relaxation_block,
               judged_force, not_stationary_words, hessian_scope_of),
           f"JSON_PATH = _mb_outfile({run_file_expr(names, ROLE_SPECTRA)})",
           # THE WALL (`engines/pyscf.md` § 3.9): the deadline this deck
           # keeps -- its relaxation stops at it, its displaced SCFs refuse
           # to start past it.
           "_MB_WALL_DEADLINE = _mb_wall_deadline()",
           ]
    return out


def _vib_relax_block(cfg, names) -> List[str]:
    """Phase 0, the measurement's precondition unless the structure is
    stated relaxed (`engines/vibration.md` § 4.2): geomeTRIC, in-process,
    BEFORE the equilibrium SCF — which then runs on the relaxed geometry
    unchanged, because this block rebinds ``mol`` and ``COORDS_EQ_ANG``.
    Every step writes the artifact, so the viewer's chip shows
    'step N, max force F' ticking down.

    The workflow knobs are honored here — the five criteria and the step
    bound go to geomeTRIC by the one composition both decks' relaxations
    hand them through (`layout.geom_kwargs`), ``on_nonconvergence`` and its
    retry budget go to the
    ONE relaxation function both PySCF decks run (`relax_policy.relax`,
    `engines/pyscf.md` § 3), which asks geomeTRIC whether it converged;
    ``write_trajectory`` hands geomeTRIC its streaming-XYZ prefix,
    ``write_molwatch_log`` composes the molwatch hooks beside the artifact
    callback, and the two ``save_*_xyz`` flags write their standalone
    files.  geomeTRIC is the one optimizer (`engines/pyscf.md` § 3).

    ``relaxation.converged`` is the judged force at the geometry reached
    against ``geom_gmax``, by the one rule (`results.judged_force`) — the
    meaning the key has on every route (`engines/vibration.md` § 4.2, § 4.3,
    § 5.5) — with the same over every atom beside it; geomeTRIC's own
    verdict, all of its criteria, decides the policy, and a warning names
    those criteria unmet, going on in the stationarity check's words
    (:func:`_not_stationary_words`) only where the judged force is above
    ``geom_gmax`` too."""
    _gmax = geom_constant("geom_gmax")
    out: List[str] = [
        "",
        "# ============================================================",
        "#  Phase 0: relaxation -- the measurement's precondition",
        "# ============================================================",
        "if not ALREADY_RELAXED:",
        "    print('=== Phase 0: the relaxation (geomeTRIC) ===')",
        "    state['phase_relaxation'] = PHASE_RUNNING",
        "    _mb_write_spectra_payload(state, JSON_PATH)",
        # WHICH SCF, should it stop, in the deck's words (`_SITE`).
        f"    {_SITE} = \"the relaxation's first geometry\"",
        f"    _mf_relax = _build_mf_at(COORDS_EQ_ANG, site={_SITE})",
    ]
    if getattr(cfg, "scf_soscf", False):
        out += [
            "    # Second-order SCF at the relax site too (the § 7a role",
            "    # table): every geometry step's SCF runs the same Newton",
            "    # solver the equilibrium one does; DIIS/damp stop",
            "    # applying under it, by design.",
            f"    _mf_relax = {keyword_on('scf_soscf', '_mf_relax')}()",
        ]
    if getattr(cfg, "write_molwatch_log", False):
        out += [
            "    # Live-watch: the relaxation phase streams the same",
            "    # molwatch log the optimization deck writes, so the",
            "    # browser's watcher covers this run's first phase too.",
            "    _mf_relax.callback = _molwatch.scf_cycle_hook",
        ]
    out += [
        "    # THE STEP'S FORCE, JUDGED BY THE ONE RULE (results.judged_force,",
        "    # science/normal-modes.md R5): over the free atoms -- a held atom",
        "    # carries the constraint force by definition, and geomeTRIC",
        "    # converges the projected gradient, so the number the chip ticks",
        "    # down is the one the criterion is about; the same over every atom",
        "    # is recorded beside it, never judged.  The last step's verdict is",
        "    # the relaxation's.",
        "    _RELAX_JUDGED = _mb_judged_force(None, N_ATOMS, FREE_ATOM_IDXS)",
        "    def _relax_cb(envs):",
        "        global _RELAX_JUDGED",
        "        # Tolerant by design: geomeTRIC's callback dict has varied",
        "        # across versions; a missing key or a table of another shape",
        "        # must not kill the run -- that step is judged by nothing.",
        "        try:",
        "            _g = envs.get('gradients')",
        "            _jf = _mb_judged_force(",
        "                None if _g is None",
        "                else np.asarray(_g, dtype=float).reshape(-1, 3),",
        f"                N_ATOMS, FREE_ATOM_IDXS, {_gmax})",
        "        except Exception:",
        "            _jf = None",
        "        state['relaxation']['n_steps'] += 1",
        "        if _jf is not None and _jf.largest_free is not None:",
        "            _RELAX_JUDGED = _jf",
        "            state['relaxation']['max_force_eh_bohr'] = _jf.largest_free",
        "            state['relaxation']['max_force_all_atoms_eh_bohr'] = (",
        "                _jf.largest_all)",
        "        _mb_write_spectra_payload(state, JSON_PATH)",
    ]
    if getattr(cfg, "write_molwatch_log", False):
        out += [
            "    def _relax_cb_both(envs):",
            "        _molwatch.opt_step_hook(envs)",
            "        _relax_cb(envs)",
        ]
        _cb = "_relax_cb_both"
    else:
        _cb = "_relax_cb"
    # GEOMETRIC'S KEYWORDS -- the five criteria and the step bound, each
    # under the catalogue's own anchor -- by the one composition both
    # decks' relaxations hand them through (`layout.geom_kwargs`).
    _opt_kw = [f"        callback={_cb},", *geom_kwargs()]
    _frozen = list(getattr(cfg, "frozen_indices", []) or [])
    if _frozen:
        out += [
            "    # Frozen atoms stay frozen through the pre-Hessian",
            "    # relaxation (frozen means frozen through every phase,",
            "    # engines/pyscf.md § 7a role table).  geomeTRIC",
            "    # takes the set as a $freeze constraints file, the",
            "    # optimization deck's own mechanism; it numbers atoms from 1",
            "    # (geomeTRIC's numbers, the atom indices + 1).  The SAME",
            "    # set is excluded from the Hessian below",
            "    # (partial Hessian), so the geometry the frequencies are",
            "    # computed at is one where the fixed atoms never moved.",
            # THE ONE WRITER both decks use (`input.emit_constraints_file`),
            # its comment line naming the read the set came from.
        ] + emit_constraints_file(_frozen, names, indent="    ")
        _opt_kw.append("        constraints=str(_FROZEN_CONSTRAINTS_PATH),")
    if getattr(cfg, "write_trajectory", False):
        out += [
            "    # geomeTRIC streams its own multi-frame XYZ under this",
            f"    # prefix (<prefix>{GEOMETRIC_APPENDS}) -- the same file the",
            "    # optimization deck's stages write.",
        ]
        # THE PREFIX IS DERIVED FROM THE STAGE'S NAMES, exactly as the
        # optimization deck's is (`pyscf/input.py`, `geometric_prefix_expr`;
        # `job-contracts.md` § 2.2a): geomeTRIC's trajectory's name, less the
        # tail geomeTRIC appends.
        from .input import geometric_prefix_expr
        _opt_kw.append(f"        prefix=str(_mb_outfile("
                       f"{geometric_prefix_expr(names)})),")
    # THE ONE RELAXATION FUNCTION (`relax_policy.relax`, imported above):
    # it asks geomeTRIC whether it converged and applies this rung's
    # on_nonconvergence to the answer -- halt stops the run here, before
    # the Hessian; continue re-enters from the geometry reached; proceed
    # returns it with False.  The recorded verdict is the judged force at
    # that geometry (R5), the key's one meaning on every route.  ITS WARNING
    # is held in the deck's words (`script_input.WORDS_NAME`), one key.
    unmet = f"{WORDS_NAME}['relaxation_unmet']"
    out += [
        "    mol, _geometric_converged = _mb_relax(",
        f"        _mf_relax, {', '.join(POLICY_CONSTANTS)},",
        "        deadline=_MB_WALL_DEADLINE,",
        *_opt_kw,
        "    )",
        # THE RELAXATION'S OWN VERDICT, into the progress log's footer
        # (`MolwatchEmitter.relaxed`), so the run's ending states geometry
        # yes / NO as the optimization deck's does (`engines/pyscf.md` § 4).
        *(["    _molwatch.relaxed(bool(_geometric_converged))"]
          if getattr(cfg, "write_molwatch_log", False) else []),
        # THE WALL STOPPED IT (`engines/pyscf.md` § 3.9): no spectrum is
        # computed past it -- the run ends failed, and a launch runs it
        # again; an unconverged relaxation below is `proceed`'s alone.
        "    _mb_stop_if_past_wall(_MB_WALL_DEADLINE)",
        "    state['relaxation']['converged'] = _RELAX_JUDGED.converged",
        "    if not _geometric_converged:",
        # GEOMETRIC'S CRITERIA UNMET, named alone: they may be its
        # displacement and energy while the judged force is within
        # geom_gmax (`engines/vibration.md` § 4.2).  Only where that force is
        # above it too does the warning go on, in the stationarity check's
        # words (§ 4.3).  The criteria unmet in the relaxation's own sentence
        # (`relax_policy.criteria_unmet_words`, imported above).
        f"        {unmet} = (",
        "            _mb_criteria_unmet_words("
        f"{geom_constant('geom_max_steps')})",
        '            + "; on_nonconvergence = proceed kept the geometry it "',
        '            "reached"',
        "            + ('.' if _RELAX_JUDGED.converged is not False else",
        "               ', and '",
        f"               + {_not_stationary_words('_RELAX_JUDGED.largest_free')}))",
        f"        state['relaxation']['warning'] = {unmet}",
    ]
    if getattr(cfg, "save_optimized_xyz", False):
        out.append(emit_title_by_verdict("_geometric_converged",
                                         indent="    "))
        out.append(emit_save_call("mol", PYSCF_OPTIMIZED, names, indent="    "))
    out += ["    COORDS_EQ_ANG = mol.atom_coords(unit='Angstrom')"]
    if bool(getattr(cfg, "symmetry", False)):
        # SYMMETRY BACK ON at the geometry reached (`engines/vibration.md`
        # § 4.2; the user, 2026-12-04: "Relax without, Hessian with"): the
        # relaxation ran on a copy without it (`_build_mf_at`), as every
        # displaced point does, and the equilibrium SCF on the CPU runs in
        # the group PySCF finds here -- its detection moves no atom -- as does the
        # Hessian where it is taken from that SCF (§ 4.4 says where not).
        out += [
            "    # Point-group symmetry back on for the equilibrium SCF, in the",
            "    # group PySCF finds at the relaxed geometry.",
            "    mol.symmetry = True",
            "    mol.build(dump_input=False)",
        ]
    out += [
        "    state['phase_relaxation'] = PHASE_COMPLETE",
        "    _mb_write_spectra_payload(state, JSON_PATH)",
        f"# Under {setting_label('already_relaxed')} nothing is relaxed here: its "
        "gradient is",
        "# checked after the equilibrium SCF below, where the mean field",
        "# exists, and a warning -- never a refusal -- carries the number.",
    ]
    return out


def _not_stationary_words(largest: str) -> str:
    """The expression a PySCF vibration's warning of a geometry off its
    stationary point is said by, at run time: the one sentence both routes
    say it in (`results.not_stationary_words`, imported from
    ``mb_pyscf.pyz``) -- ``largest``, the script's expression for the judged
    force, against this calculation's ``geom_gmax`` -- both numbers in the
    unit every page spells a force in atomic units (`units.UNIT_ON_A_PAGE`).
    The stated-relaxed gradient check (:func:`_vib_gradient_check`) and the
    relaxation that stopped short of geomeTRIC's criteria with its force
    above it too (:func:`_vib_relax_block`) say it."""
    unit = UNIT_ON_A_PAGE["Eh/bohr"]
    gmax = geom_constant("geom_gmax")
    return (f"_mb_not_stationary_words(f'{{{largest}:.2e}} {unit}', "
            f"f\"this calculation's largest-force criterion (geom_gmax) of "
            f"{{{gmax}:.1e}} {unit}\")")


def _vib_gradient_check() -> List[str]:
    """The already-relaxed assertion's honesty check — placed AFTER the
    equilibrium SCF (the mean field exists there), warns with the numbers,
    never refuses: skipping was a deliberate choice.  The force is judged
    by the one rule both routes judge by (`results.judged_force`, R5), and
    its warning is the one both routes say (`results.not_stationary_words`,
    `engines/vibration.md` § 4.3, § 5.5); its remedy is THE one text the
    SIESTA finish and `prep` write too (`vibrational_analysis.
    nonstationary_remedy`), written into the deck's words
    (`script_input.WORDS_NAME`) as a literal at render time."""
    from ..spectra.vibrational_analysis import nonstationary_remedy
    _remedy = nonstationary_remedy(None)
    _gmax = geom_constant("geom_gmax")
    warned = f"{WORDS_NAME}['not_stationary']"
    # A LABEL IN THE GENERATED SCRIPT is quoted by Python's own repr, never
    # inside a quote of ours.
    relaxed = setting_label("already_relaxed")
    banner = f"=== Phase 1: the gradient check ({relaxed}) ==="
    relaxed_on = f"  {relaxed} is on, so this run "
    return [
        "",
        "if ALREADY_RELAXED:",
        f"    print({banner!r})",
        "    try:",
        "        # Judged in the subspace that is diagonalised (science/",
        "        # normal-modes.md R5): a held atom carries the constraint",
        "        # force by definition, and that number says nothing about",
        "        # whether the free atoms sit at their stationary point.",
        "        # Both are recorded; only the free one is judged.",
        "        _jf0 = _mb_judged_force(",
        "            _mb_as_numpy(mf.nuc_grad_method().kernel()), N_ATOMS,",
        f"            FREE_ATOM_IDXS, {_gmax})",
        "        state['relaxation']['max_force_eh_bohr'] = _jf0.largest_free",
        "        state['relaxation']['max_force_all_atoms_eh_bohr'] = _jf0.largest_all",
        "        state['relaxation']['converged'] = _jf0.converged",
        "        if not _jf0.converged:",
        f"            {warned} = ({_not_stationary_words('_jf0.largest_free')}",
        f"                + {relaxed_on!r}",
        "                'carries on.  '",
        f"                + {_remedy!r})",
        f"            print('WARNING: ' + {warned})",
        f"            state['relaxation']['warning'] = {warned}",
        "        _mb_write_spectra_payload(state, JSON_PATH)",
        "    except Exception as _e:  # the check must never kill the run",
        "        print(f'gradient check skipped: {_e}')",
    ]


def _vib_thermo_block() -> List[str]:
    """RRHO thermochemistry into the ``thermo`` block, from the mode list
    the hessian block just wrote.  Every entry of that list is a vibration
    (the whole-body motions were projected out before diagonalising), so
    nothing here filters for one; an IMAGINARY mode has no harmonic
    partition function and is excluded with its count recorded.  Regime
    honesty: a free molecule gets full RRHO via PySCF's own
    ``thermo.thermo``; a system with atoms held gets the VIBRATIONAL
    contributions only, stated -- there is no gas-phase translational or
    rotational partition function to add.  ONE quantity under one label
    (engines/vibration.md § 4.7): the headline and every point of the grid are the
    same sum, and the headline temperature is on the grid.  ITS NOTES -- why
    a block is vibrational only, what the full one is -- are held in the
    deck's words (`script_input.WORDS_NAME`), one key each."""
    from ..spectra.normal_modes import LOW_MODES_CAVEAT
    held, full, failed = (f"{WORDS_NAME}[{key!r}]" for key in (
        "vibrational_only_held", "full_rrho", "rrho_failed"))
    return [
        "",
        "# ============================================================",
        "#  Phase 2: the thermochemistry (engines/vibration.md 4.7)",
        "# ============================================================",
        "print('=== Phase 2: the thermochemistry ===')",
        "# Every mode is a vibration -- the whole-body motions were removed",
        "# before diagonalising -- so nothing here filters for one.  An",
        "# imaginary mode has no harmonic partition function; it is left out",
        "# and the count is recorded, never dropped in silence.",
        "# ONE QUANTITY UNDER ONE LABEL: the headline and every grid point are",
        "# the same sum, the headline temperature ON the grid.  Free molecule:",
        "# PySCF's full RRHO (electronic + translational + rotational +",
        "# vibrational) at each T.  Atoms held -- or a free molecule whose full",
        "# RRHO failed -- the vibrational-only block both engines write, from",
        "# its one home (spectra/normal_modes, imported above), its note",
        "# saying why.",
        "_T_GRID = _mb_thermo_temperatures(THERMO_T_K)",
        # WHY, in the one wording the Methods paragraph says it in
        # (`vibration_emitters._VIBRATIONAL_ONLY_HELD`).
        f"{held} = {_VIBRATIONAL_ONLY_HELD!r}",
        f"_why_vib_only = None if not FROZEN_ATOM_IDXS else {held}",
        "if _why_vib_only is None:",
        "    # The same signed omega the modes were reported from, in atomic",
        "    # units, of the eigenvalues the one assembly handed back (its one",
        "    # home, spectra.normal_modes.signed_omega; engines/vibration.md",
        "    # 4.1); pyscf's thermo keeps the positive ones itself.",
        "    _OMEGA_AU = _mb_signed_omega(_MODES.eigenvalues)",
        "    try:",
        "        def _rrho_at(_T):",
        "            _r = _pyscf_thermo.thermo(mf, _OMEGA_AU, float(_T),",
        # THE ATMOSPHERE IN PASCALS, from its one home (`constants`).
        f"                                   THERMO_P_ATM * {ATM_PA!r})",
        "            return {'zpe_eh': float(_r['ZPE'][0]),",
        "                    'u_vib_eh': float(_r['E_vib'][0]) - float(_r['ZPE'][0]),",
        "                    'h_eh': float(_r['H_tot'][0]),",
        "                    's_eh_k': float(_r['S_tot'][0]),",
        "                    'g_eh': float(_r['G_tot'][0])}",
        "        # THE GRID'S ONE ASSEMBLY, both regimes' (normal_modes.thermo_grid):",
        "        # the five numbers at each temperature, each by its key's name.",
        "        _grid = _mb_thermo_grid(_T_GRID, _rrho_at)",
        f"        {full} = (",
        "            'Full rigid-rotor harmonic-oscillator (RRHO) thermochemistry of '",
        "            'the free molecule as an ideal gas at this temperature and '",
        "            'pressure -- electronic, translational, rotational and '",
        "            'vibrational -- via PySCF thermo, the headline and the grid '",
        "            'alike.  Good for gas-phase reaction and binding free energies '",
        "            'against species computed the same way; '",
        # THE ONE CAVEAT on a harmonic entropy, both regimes' notes'
        # (`normal_modes.LOW_MODES_CAVEAT`), written at render.
        f"            + {LOW_MODES_CAVEAT!r})",
        "        state['thermo'] = _mb_thermo_block(",
        "            'rrho', THERMO_T_K, THERMO_P_ATM, _grid,",
        "            n_modes=len(state['modes']),",
        "            n_imag_excluded=sum(1 for m in state['modes'] if m['has_imag']),",
        "            n_rigid=N_RIGID,",
        f"            note={full})",
        "    except Exception as _e:",
        "        print(f'full-RRHO thermo unavailable ({_e}); '",
        "              'vibrational-only values recorded')",
        f"        {failed} = (",
        "            f'PySCF thermo could not give the full RRHO '",
        "            f'for this free molecule ({_e})')",
        f"        _why_vib_only = {failed}",
        "if _why_vib_only is not None:",
        "    state['thermo'] = _mb_vibrational_only_thermo(",
        "        [m['frequency_cm1'] for m in state['modes']],",
        "        [m['has_imag'] for m in state['modes']], THERMO_T_K,",
        "        e_ref_eh=float(E_eq), n_rigid=N_RIGID, why=_why_vib_only)",
        "_mb_write_spectra_payload(state, JSON_PATH)",
    ]


def _vib_ir_only_block() -> List[str]:
    """Phase 3 with infrared asked and Raman not (`engines/vibration.md`
    § 4.6): IR independent of Raman.

    TWO ROUTES TO THE SAME TENSOR, chosen at RUN time because the choice
    depends on the env the deck lands in, not the machine that wrote it:

    * ``dipole_derivatives`` already filled ``DMU_DR`` analytically, off
      the Hessian's own CPHF solution -- see
      ``spectra.pyscf_vibration``.  Nothing to do here but project.
    * It did not (an atom is held, ``pyscf.prop.infrared`` is absent, or
      the analytic route failed and said why), so the dipole is
      finite-differenced by the one displaced-point sweep
      (`vibration_emitters._emit_displacement_sweep`): 6N extra SCFs for
      the same numbers.

    Either way the one per-mode projection runs verbatim, so the two
    paths cannot disagree about the formula -- only about how dmu/dR was
    obtained, which ``state['ir_route']`` records for the reader.  Raman's
    flag says *not requested* from the first write.
    """
    out = [
        "",
        "# ============================================================",
        "#  Phase 3: infrared intensities",
        "# ============================================================",
        "# The dipole sweep writes nothing until it ends, so the flag is what",
        "# tells a reader the intensities are still coming (vibration.md 4.9).",
        "state['phase_ir'] = PHASE_RUNNING",
        "_mb_write_spectra_payload(state, JSON_PATH)",
        "if DMU_DR is None:",
        "    print('=== Phase 3: infrared intensities (the dipole sweep) ===')",
        *_emit_displacement_sweep(polarizability=False, dipole=True,
                                  indent="    "),
        "else:",
        "    print('=== Phase 3: infrared intensities (analytic dmu/dR, no "
        "extra SCFs) ===')",
        "modes_payload = state['modes']",
    ]
    # The projection emits ITS OWN per-mode loop (reading
    # NORM_MODES_CANONICAL, which the Hessian block defines on every
    # path).
    out.extend(_emit_ir_projection())
    out += [
        "state['phase_ir'] = PHASE_COMPLETE",
        "_mb_write_spectra_payload(state, JSON_PATH)",
    ]
    return out


def vibration_spec(struct: Structure, cfg, *, names) -> "_sc.DeckSpec":
    """The vibration calculation's DeckSpec — the seam's answer for
    ``calculation = 'vibration'`` (PySCF first; the shape admits others).
    ``names`` are the stage's (`runfiles.RunNames`): every name the deck
    chooses is theirs."""
    view = VibrationConfigView(cfg, struct)
    # THE ONE PLACEMENT, computed once (`model/structure-periodicity.md`
    # § 6.0): the molecule block writes these positions and the deck's
    # ENGINE-OFFSET record states the same frame.
    from ..cell import to_engine as _to_engine
    _frame = _to_engine(struct)

    def _vib_deck(struct_, cfg_) -> str:
        # THE COMPOSITION: the Methods prose, the shared
        # runtime/threading/GPU glue, the aliasing block, with the
        # vibration insertions at their run positions: the kind's constants,
        # the hoisted displaced helpers (pure defs; the
        # relaxation's driver needs `_build_mf_at` early), the relaxation
        # before the equilibrium SCF, the gradient check after it, the
        # thermochemistry after the Hessian, and the IR-only arm.
        # NO validation call here -- deliberately.  The settings gate is
        # ONE step of the pipeline (render_deck STEP 3.3), and it reads
        # `calculation` off this spec to compose the kind's science
        # (the kind table's ``validator``).
        from ..references import cited_keys
        from ..spectra.methods import render_methods_md
        methods_md = render_methods_md(
            view, fragment_md=pyscf_methods_fragment(view), struct=struct)
        bibliography_keys = cited_keys(methods_md)
        out: List[str] = []
        out += _emit_header_docstring(struct, view, methods_md=methods_md,
                                      names=names)
        # Its run settings first, in their block (`job-contracts.md` § 3.1),
        # then the deck's anchor and the bundle, its threads and what it
        # records about itself -- the run's own set-up, from the bundle
        # (`input.emit_script_head`, `engines/pyscf.md` § 3) -- then its
        # words, before anything that says one (`input.emit_words`).
        out += emit_run_settings_block(view)
        out += emit_script_head()
        out += emit_runtime_facts()
        out += emit_words(CREATED_BY)
        out += _emit_imports(view)
        out += emit_pyscf_threads()
        out += _emit_constants(view, methods_md=methods_md,
                               bibliography_keys=bibliography_keys)
        out += _vib_constants(cfg, names)
        # The SCF dresser + density_fit kw -- generated from
        # SCF_SECTION + layout.line (pyscf.md § 7a): every mf this
        # deck builds calls _mb_configure_scf, so the machinery knobs
        # apply identically at the equilibrium, displaced and
        # relaxation sites.
        from .scf_setup import (emit_theory_configure_fn,
                                emit_scf_configure_fn,
                                emit_density_fit_kw,
                                emit_solvent_apply_fn)
        out += emit_scf_configure_fn(cfg, verbose=bool(getattr(cfg, 'verbose_comments', True)))
        # The level-of-theory dresser beside the SCF one:
        # functional / grid / dispersion get ONE spelling, generated from
        # the same section and line the optimization deck's layout walks
        # -- on every deck, since the dispersion correction applies to
        # Hartree-Fock too (pyscf.md § 7a).
        out += emit_theory_configure_fn(cfg, verbose=bool(getattr(cfg, 'verbose_comments', True)))
        out += [""] + emit_density_fit_kw(cfg)
        out += emit_solvent_apply_fn(cfg)
        # THE GPU, probed at the run's start (`runtime_info.probe_gpu`);
        # ``USE_GPU`` is the block's.  Its ONE way of using
        # the device is class selection, below: every mf it builds is
        # gpu4pyscf's when the probe found the GPU -- never the
        # optimization deck's promotion (`to_gpu`).
        out += emit_gpu_probe()
        out.append("if _USING_GPU:")
        out.append("    from gpu4pyscf import scf as _gpu_scf")
        if view.is_dft:
            out.append("    from gpu4pyscf import dft as _gpu_dft")
            out.append("    _scf = _gpu_scf")
            out.append("    _dft = _gpu_dft")
        else:
            out.append("    _scf = _gpu_scf")
            out.append("    _dft = None")
        out.append("else:")
        out.append("    _scf = scf")
        if view.is_dft:
            out.append("    _dft = dft")
        else:
            out.append("    _dft = None")
        out += _emit_build_mol(struct, view, names=names,
                               positions=_frame.positions)
        # The standalone-geometry writer
        # and the live-watch emitter ride the same homes the
        # optimization deck uses -- emit_save_helper and
        # emit_molwatch_emitter are input.py's own, imported, so the
        # two decks cannot drift about either text; the code both call
        # is imported from mb_pyscf.pyz at the top (_vib_constants).
        # THE RUN'S STRUCTURE AS ITS SIDECAR, in every vibration deck: the
        # result states its structure from it (engines/vibration.md § 6.10,
        # part 1).
        from .input import sidecar_for, emit_sidecar_constant
        out += emit_sidecar_constant(sidecar_for(struct))
        if getattr(cfg, "save_initial_xyz", False) or getattr(
                cfg, "save_optimized_xyz", False):
            from .input import emit_save_helper
            out += emit_save_helper(bool(getattr(cfg, "verbose_comments", True)))
        if getattr(cfg, "save_initial_xyz", False):
            out.append(emit_save_call("mol", ROLE_INITIAL, names))
        # THE SCF'S CRITERIA, read off a solver this deck's own dresser
        # configures -- every mf here is built through it -- once per run:
        # the progress log states them as the optimization deck's does, and
        # the probe's record states the tolerances its noise is read
        # against (`engines/vibration-record.md` § 4).
        from .input import emit_molwatch_emitter, emit_scf_criteria_readback
        # The solver asked is THIS run's class (`layout.scf_class`).
        from .layout import scf_module
        out.append(f"_mb_scf_probe = _mb_configure_scf("
                   f"{scf_module(view.state)}.{view.scf_class}(mol))")
        out += emit_scf_criteria_readback("_mb_scf_probe")
        out.append("del _mb_scf_probe")
        if getattr(cfg, "write_molwatch_log", False):
            # THE ATOMS THIS RUN HOLDS -- the set its relaxation freezes
            # (`_vib_relax_block`) -- go into its log's header, as the
            # optimization deck's do (`model/parse.md` § 5.3); its writer
            # named as this deck's spec names it, through its words.
            out += emit_molwatch_emitter(
                bool(getattr(cfg, "verbose_comments", True)), cfg, names,
                frozen_atoms=list(view.frozen_indices))
        out += _emit_frozen_mask()
        out += _emit_initial_state()
        out += _emit_displaced_scf_helpers(view)
        # The VIEW, not the raw config: the relax block needs the frozen
        # set (a structure-side fact the view reads off the structure), and
        # the view forwards every config field it does not bridge.
        out += _vib_relax_block(view, names)
        out += _emit_equilibrium_scf(view, names)
        out += _vib_gradient_check()
        out += _emit_gpu_coverage_probe()
        out += _emit_hessian_block()
        out += _vib_thermo_block()
        # A PHASE NEVER ASKED FOR is `not requested` from the first write
        # (`_emit_initial_state`, vibration.md § 4.9), so it has no block.
        if view.compute_raman:
            out += _emit_raman_block(view)
        elif view.compute_ir:
            out += _vib_ir_only_block()
        if view.es_mode_selection != "skip":
            out += _emit_es_loop()
        out += _emit_final_summary()
        return "\n".join(out) + "\n"

    from . import layout as _layout
    return _sc.DeckSpec(
        engine="pyscf",
        calculation="vibration",
        engine_frame=_frame,
        layout=(_sc.Block("the vibration deck (the emitted blocks + the "
                          "relaxation/thermo/IR blocks)", _vib_deck),),
        # The engine's own line/provenance answers, shared with the
        # optimization deck -- one syntax per engine, not per kind.
        # The DFT test reads the method item -- DFT or HF, nothing else
        # -- so a Hartree-Fock deck writes no mf.xc /
        # grids lines.
        line=_layout.line(cfg,
                          is_dft=cfg.is_dft),
        created_by=CREATED_BY,
        # The engine's own deck gate, shared with the optimization deck:
        # it parses (a non-compiling deck dies on the queue after the
        # wait -- the shipped ECP double-kwarg was exactly this class),
        # it builds a molecule, and its JOB literal is the stamped
        # identity.  The artifact bar (.spectra.json, schema-valid)
        # remains the E2E proof; this gate is the prep-time one.
        check_rules=_layout.check_rules,
    )
