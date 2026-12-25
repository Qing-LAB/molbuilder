"""The vibration deck's emission library -- PySCF block emitters.

Composed by :func:`molbuilder.pyscf.vibration_deck.vibration_spec`; what
each block computes, phase by phase, is `engines/vibration.md` § 4.

Each ``_emit_*`` function returns lines of the runnable deck.  The
deck writes ``<job>.spectra.json`` incrementally, atomically replacing
the file at each phase boundary so a live-watch poller never sees a
torn document.  The wire format is the engine-agnostic
:class:`SpectraResults` shape.

The scientific choices this module's script makes, each from its home:

  * ONE harmonic analysis for free and held atoms alike: the free-free
    block of the true Hessian, mass-weighted, diagonalised in the
    complement of the whole-body motions that survive holding the frozen
    set -- `spectra.normal_modes` (science/normal-modes.md R1-R4), with
    the steps after it, through the modes' one assembly both routes call,
    which the deck imports from ``mb_pyscf.pyz``
    (`spectra.results.result_modes`);
  * eigenvalue → cm⁻¹ through the one constant both routes share
    (`spectra.normal_modes.frequencies_cm1`, the eigenvalues in
    Eh/(Bohr²·amu)), inside that assembly;
  * infrared and Raman from dμ/dR_k and dα/dR_k (k over the free
    Cartesians), each projected onto the mass-weighted mode eigenvectors
    by the one projection (`vibration.projected_on_mode`): the infrared's
    orientation average by its one home (`spectra.activity.
    ir_strength_km_mol`), the Raman activity by Placzek's
    45·a'² + 7·γ'² [Wilson1955, Komornicki1979] (`engines/vibration.md`
    § 4.6);
  * per-mode SCFs at the nodes of each selected mode's thermal state at
    the probe's temperature (`vibration.probe_rule`, each geometry
    `vibration.displaced`) for the modes selected by
    :func:`spectra.selection.select_modes` (`engines/vibration.md` § 4.8,
    `engines/vibration-record.md` § 4).

The emitted deck's header docstring is the Methods paragraph from
:func:`spectra.methods.render_methods_md` (the engine-specific
fragment is :func:`pyscf_methods_fragment` below) plus a bibliography
listing -- so a user reading the file can distil a Methods section
verbatim.

Every molbuilder function the deck runs is imported from ``mb_pyscf.pyz``
beside it -- ``engines/vibration.md`` § 4.1 lists the vibration's own by
name (the head's thread and GPU set-up are ``engines/pyscf.md`` § 3's), and
``engines/pyscf.md`` § 3 what stays written as text: the run itself, its
values, its dressers and set-up, its per-run helpers and the Raman
activity's formula, which has no branch.

PROVENANCE -- WHERE EVERY NUMBER COMES FROM.  This module writes a script whose
output is a quantitative result, so the chain from PySCF's own objects to each
sidecar key is stated in `engines/vibration.md` § 6.4 and must be kept true here.  The
distinction that matters:

  * PASSED THROUGH -- `scf_energy_eh` is `mf.kernel()`'s return,
    `mo_energies_eh` is `mf.mo_energy`.  These are PySCF's numbers.  What is
    ours is that they reach the right key in the right unit, unrounded.
    `frequency_cm1` is ours: the eigenvalues of molbuilder's one harmonic
    path (`spectra.normal_modes`), converted by its one constant.
  * DERIVED -- `homo_idx` (from `mf.mo_occ`), `ir_intensity_km_mol` (from
    `mf.dip_moment` at displaced geometries) and `raman_activity_a4_amu` (from
    the polarizability, in Bohr^3, converted once).  **These are ours to get
    wrong**, and they are what this module's tests can meaningfully guard.

A DERIVED rule that has a BRANCH lives as a callable function, which the
script imports (see `spectra.pyscf_vibration.homo_index`), so one
implementation runs and is tested.  A branchless one may stay inline; if it
grows a branch, it moves.  That rule is stated once in
`siesta/makov_payne.py` and applies here too.
"""
from __future__ import annotations

from typing import List

from typing import TYPE_CHECKING
if TYPE_CHECKING:            # annotation only -- importing
    # vibration_deck at run time would cycle (it imports this).
    from .vibration_deck import VibrationConfigView
from ..constants import IR_KM_MOL_PER_D2_A2_AMU
from ..structure import Structure, atom_words
from ..units import UNIT_ON_A_PAGE

#: THE COORDINATE'S UNIT as every page and line spells it
#: (`units.UNIT_ON_A_PAGE`), in the probe's printed lines.
_Q_UNIT = UNIT_ON_A_PAGE["amu^1/2 angstrom"]
#: ...and a wavenumber's.
_WAVENUMBER_UNIT = UNIT_ON_A_PAGE["cm-1"]

def engine_label(cfg) -> str:
    """The engine line of a deck's header: what this deck computes -- the
    analytic Hessian, and the dipole and polarizability derivatives where
    infrared and Raman were asked."""
    return ("PySCF (analytic Hessian"
            + (" + dμ/dR" if cfg.compute_ir else "")
            + (" + dα/dR" if cfg.compute_raman else "") + ")")

#: THE LINE THIS DECK PRINTS WHEN IT REACHES ITS OWN END -- the spectrum
#: deck's own, declared in `end_lines` beside the relaxation deck's.
from .end_lines import SPECTRUM_END_MARKER   # noqa: E402
from ..envs.hints import (fix_cmd as _fix_cmd,  # noqa: E402
                           where_typed as _where_typed)

from ..deck_record import BUILD_NAME
from .script_input import (BIBLIOGRAPHY_NAME, CONFIG_NAME, METHODS_NAME,
                           RESULT_VERSION_NAME, RUNTIME_NAME, WORDS_NAME)
from ..runfiles import PYSCF_BUNDLE
from ..template import setting_label
from ..spectra.result_keys import FORCE_CONSTANTS_KEY
from ..spectra.results import (PHASE_COMPLETE, PHASE_EMPTY,
                               PHASE_NOT_REQUESTED, PHASE_RUNNING,
                               ROUTE_FINITE_DIFFERENCE, ROUTE_NONE,
                               SCHEMA_VERSION)
from ..spectra.selection import frequency_range_words
#: THE PySCF ENV'S ONE REPAIR, both decks' (`pyscf.input`).
from .input import pyscf_repair_command


#: THE STEP OF THE DISPLACED-POINT SWEEP, Å -- the one step every central
#: difference over the free Cartesians takes: the polarizability's dα/dR
#: (Raman) and the dipole's dμ/dR (infrared by finite differences, alone or
#: riding the Raman sweep), `engines/vibration.md` § 4.6.
#:
#: Central-difference truncation error scales as (δ²·f'''(R) / 6), f the
#: polarizability or the dipole; a smaller step meets the SCF's noise
#: instead.  Not exposed as a config knob because tuning it without changing
#: the SCF convergence tolerance accomplishes nothing, and it has no
#: scientific interpretation -- it's a numerical-stability knob, not a
#: physical one.
_SWEEP_STEP_ANG = 0.005

#: HOW A MEAN FIELD READ FOR ITS POLARIZABILITY IS BUILT -- the sweep's
#: points with Raman on, and the polarizability at the equilibrium: on the
#: CPU, because molbuilder calls PySCF's CPU polarizability (gpu4pyscf ships
#: one, not called here, `engines/pyscf.md` § 2a), and without density
#: fitting, because pyscf-properties has no density-fitted one
#: (`engines/vibration.md` § 4.6).  ``_build_mf_at``'s keywords, one spelling.
_POLARIZABILITY_BUILD = "density_fit=False, force_cpu=True"

#: WHY A VIBRATION WITH ATOMS HELD GETS VIBRATIONAL-ONLY THERMOCHEMISTRY --
#: one wording, said in the result's thermochemistry note (the deck's words,
#: `vibration_deck`) and in the Methods paragraph
#: (:func:`pyscf_methods_fragment`); `engines/vibration.md` § 4.7.
_VIBRATIONAL_ONLY_HELD = ("atoms are held, so the system has no gas-phase "
                          "translational or rotational partition function")

#: WHICH SCF A MEAN FIELD AT A GEOMETRY IS, in the deck's words
#: (`script_input.WORDS_NAME`, one key): set before each ``_build_mf_at`` that
#: must converge and handed to it by its keyword, so a rewording of the
#: stop's words changes no statement the same-calculation reading compares
#: (`execution/job-request.md` § 6).
_SITE = f"{WORDS_NAME}['scf_site']"
#: ...and the atom the displaced-point sweep is pushing, as every message
#: names an atom (`structure.atom_words`), in the same words.
_SWEEP_ATOM = f"{WORDS_NAME}['sweep_atom']"
#: WHY A PROBE'S NODE FAILED, in the deck's words (one key): its SCF did not
#: converge, or stopped with an error -- the node recorded as failed while
#: the rest go on (`engines/vibration.md` § 4.8), so a release that words it
#: otherwise changes no statement the same-calculation reading compares.
_NODE_WHY = f"{WORDS_NAME}['node_why']"
_NODE_UNCONVERGED = "the SCF did not converge"
_NODE_STOPPED = "the SCF stopped"


# --------------------------------------------------------------------- #
# Header docstring + Methods paragraph                                  #
# --------------------------------------------------------------------- #


def _emit_header_docstring(struct: Structure,
                           cfg: "VibrationConfigView",
                           *,
                           methods_md: str,
                           names) -> List[str]:
    """Triple-quoted Methods + Outputs + Dependencies block.

    The Methods paragraph is the prose the result carries (`methods_text`)
    and the Results panel shows.  What the load adds to the panel's copy --
    which infrared route ran and the sentence of each view the page shows
    (`engines/vibration.md` § 4.10) -- is not here: the script is written
    before it runs.  ``methods_md`` is computed once in the deck composer
    (:func:`molbuilder.pyscf.vibration_deck.vibration_spec`)
    and threaded through here + ``_emit_constants``.
    """
    out: List[str] = []
    out.append('"""PySCF Spectra input script generated by molbuilder.')
    out.append("")
    from .input import docstring_words
    out.append(f"System    : "
               f"{docstring_words(getattr(struct, 'title', None) or 'untitled')}")
    out.append(f"Engine    : {engine_label(cfg)}")
    # The level of theory as run: a Hartree-Fock run names no functional,
    # since it has none, whatever that item holds; the dispersion
    # correction applies to either method (vibration.md § 4.10).
    if cfg.is_dft:
        out.append(f"Method    : {cfg.scf_class} / {cfg.functional} / {cfg.basis}")
    else:
        out.append(f"Method    : {cfg.scf_class} (Hartree-Fock) / {cfg.basis}")
    if cfg.dispersion != "none":
        out.append(f"Dispersion: {cfg.dispersion}")
    from .scf_setup import solvent_header_lines
    out += solvent_header_lines(cfg)
    out.append(f"Atoms     : {getattr(struct, 'n_atoms', len(struct.elements))}")
    out.append(f"Job name  : {cfg.job_name}")
    out.append("")
    # HOW TO RUN IT and THE OUTPUTS, the blocks both decks write
    # (`input.emit_run_with`, `input.emit_outputs_block`).
    from .input import emit_outputs_block, emit_run_with
    out += emit_run_with(names)
    out.append("")
    _relaxes = not bool(getattr(cfg, "already_relaxed", False))
    out += emit_outputs_block(
        names, spectra=True,
        log=bool(getattr(cfg, "log_file", False)),
        chk=bool(getattr(cfg, "chkfile", False)),
        initial=bool(getattr(cfg, "save_initial_xyz", False)),
        optimized=_relaxes and bool(getattr(cfg, "save_optimized_xyz", False)),
        trajectory=_relaxes and bool(getattr(cfg, "write_trajectory", False)),
        progress_log=bool(getattr(cfg, "write_molwatch_log", False)),
        held=_relaxes and bool(getattr(cfg, "frozen_indices", None)))
    out.append("")
    if cfg.compute_ir or cfg.compute_raman:
        # WHAT IS VALIDATED, by pointer to the chapters that state it --
        # each a document that exists.
        out.append("*** WHAT IS VALIDATED: engines/vibration.md § 4.6 and "
                   "science/normal-modes.md § 4a.7 ***")
    if cfg.compute_ir:
        out.append("    `ir_intensity_km_mol` values in the JSON are the")
        out.append("    orientation average of the dipole-moment derivative")
        out.append(f"    projected onto each mode, {IR_KM_MOL_PER_D2_A2_AMU:g} "
                   f"km/mol per")
        out.append("    (D/Å)²/amu.  HOW dmu/dR was obtained is")
        out.append("    decided at RUN time and recorded in the JSON as")
        out.append("    `ir_route` -- analytic, off the Hessian's own CPHF")
        out.append("    solution, or central finite differences.  This")
        out.append("    header cannot say which: the script is written before")
        out.append("    it runs, and the analytic route needs a module that")
        out.append("    no PyPI release of pyscf-properties carries.")
        out.append("    For CHARGED molecules the dipole is taken about the")
        out.append("    fixed point (0, 0, 0), PySCF's default.  With no atom")
        out.append("    held every vibration keeps the centre of mass still and")
        out.append("    the intensities are well defined.  With atoms held a")
        out.append("    mode can move it, and the intensity then includes the")
        out.append("    net charge's own motion, q·dR_cm/dQ.")
    if cfg.compute_ir or cfg.compute_raman:
        out.append("")
    out.append("Dependencies:")
    out.append("    Use the generated molbuilder run script after bootstrap:")
    out.append("        " + _fix_cmd("bootstrap", "--yes") + _where_typed())
    out.append("")
    # ---- Methods paragraph (verbatim).  Indented one space so the
    # triple-quoted docstring doesn't get confused by `"""` inside
    # nested example markdown.  Markdown survives unmodified.
    out.append("Methods (manuscript-ready prose):")
    out.append("")
    for line in methods_md.splitlines():
        out.append(f"  {line}" if line else "")
    out.append('"""')
    out.append("")
    return out


# --------------------------------------------------------------------- #
# Imports                                                               #
# --------------------------------------------------------------------- #

def _emit_imports(cfg: "VibrationConfigView") -> List[str]:
    out: List[str] = []
    out.append("import time")
    out.append("")
    out.append("import numpy as np")
    # PySCF imports -- pin to the modules we actually use so the
    # error trail on a missing-dep is targeted.
    if cfg.is_dft:
        out.append("from pyscf import gto, scf, dft")
    else:
        out.append("from pyscf import gto, scf")
    out.append("from pyscf.hessian import thermo as _pyscf_thermo")
    out.append("")
    return out


def _emit_constants(cfg: "VibrationConfigView",
                    *,
                    methods_md: str,
                    bibliography_keys: List[str]) -> List[str]:
    """Pin runtime constants the user can tweak inline if they
    re-run the script with a small parameter change.

    ``methods_md`` and ``bibliography_keys`` are computed once in the
    deck composer (`vibration_deck.vibration_spec`) and threaded
    through.
    """
    out: List[str] = []
    out.append("# ============================================================")
    out.append("#  Constants  (mirrored from VibrationConfigView at render time)")
    out.append("# ============================================================")
    out.append(f"{RESULT_VERSION_NAME} = {int(SCHEMA_VERSION)}")
    out.append(f"JOB            = {cfg.job_name!r}")
    # _mb_outfile is emitted ONCE, by the deck's own block from the one
    # definition every PySCF deck carries (`input.emit_outfile_helper`,
    # beside the script).
    out.append("")
    # THE PHASE WORDS, written from their one home at render
    # (`spectra.results.PHASE_*`), as the schema version is.
    out.append("# Phase status vocabulary -- molbuilder.spectra.results's,")
    out.append("# so the on-disk JSON round-trips into the typed SpectraResults.")
    out.append(f"PHASE_EMPTY    = {PHASE_EMPTY!r}")
    out.append(f"PHASE_RUNNING  = {PHASE_RUNNING!r}")
    out.append(f"PHASE_COMPLETE = {PHASE_COMPLETE!r}")
    out.append(f"PHASE_NOT_REQUESTED = {PHASE_NOT_REQUESTED!r}   # never asked for; terminal (vibration.md 4.9)")
    out.append("")
    out.append("# The SCF class + functional + basis + dispersion.  The class is")
    out.append("# composed from the method and the spin treatment (pyscf/layout.py")
    out.append("# scf_class) -- never left for PySCF to re-rule.")
    out.append(f"SCF_CLASS                  = {cfg.scf_class!r}")
    # A Hartree-Fock run has no functional (`PySCFConfig.is_dft`); the
    # constant says so rather than carry a value nothing reads
    # (vibration.md § 4.10).  The dispersion correction applies to either
    # method.
    out.append(f"FUNCTIONAL                 = "
               f"{(cfg.functional if cfg.is_dft else None)!r}")
    out.append(f"BASIS                      = {cfg.basis!r}")
    out.append(f"DISPERSION                 = {cfg.dispersion!r}")
    out.append(f"DENSITY_FIT                = {bool(cfg.density_fit)!r}")
    out.append("")
    out.append("# SCF knobs.")
    out.append(f"SCF_MAX_CYCLE              = {int(cfg.scf_max_cycle)!r}")
    # No grid under Hartree-Fock either -- the same rule as FUNCTIONAL's.
    out.append(f"GRID_LEVEL                 = "
               f"{(int(cfg.grid_level) if cfg.is_dft else None)!r}")
    # MAX_MEMORY_MB and USE_GPU are the run-settings block's, at the
    # script's head (`job-contracts.md` § 3.1).
    out.append(f"VERBOSE                    = {int(cfg.verbose)!r}")
    out.append("")
    out.append("# Frozen atoms: the structure-side set, by 0-based index.")
    out.append(f"FROZEN_INDICES_USER        = {list(cfg.frozen_indices)!r}  "
               f"# 0-based")
    # THE AXES gto.M COMPUTES ON -- a cluster's, from the one door
    # (`cell.engine_axis_kinds`), the axes the Methods count and the
    # settings check counted the same motions on.
    out.append(f"AXIS_KIND                  = {tuple(cfg.axis_kind)!r}  "
               f"# a molecule in free space")
    out.append("")
    out.append("# Spectrum knobs.")
    out.append(f"COMPUTE_RAMAN              = {bool(cfg.compute_raman)!r}")
    # RAMAN FOR, the setting both engines share (engines/vibration.md
    # § 3.1): the sweep gives every mode at once, so the deck says what a
    # range asked here does -- nothing.
    if cfg.compute_raman:
        asked = (frequency_range_words(cfg.raman_freq_min_cm1,
                                       cfg.raman_freq_max_cm1)
                 if cfg.raman_modes == "range" else "")
        out.append("# Raman for every mode: the polarizability sweep gives "
                   "them all at once"
                   + (f" -- the range asked, {asked}, narrows nothing here"
                      if asked else ""))
    out.append(f"COMPUTE_IR                 = {bool(cfg.compute_ir)!r}")
    # THE PROBE'S STATE AND ITS NODES (engines/vibration-record.md § 4): each
    # selected mode is computed at the nodes of its thermal state at this
    # temperature, by the frame rule a mode's own set is made by.
    out.append(f"PROBE_TEMPERATURE_K        = {float(cfg.probe_temperature_K)!r}  "
               f"# the probe's thermal state")
    out.append(f"PROBE_NODES                = {int(cfg.probe_nodes)!r}  "
               f"# the nodes of its rule; node 0 the equilibrium")
    out.append(f"SWEEP_STEP_ANG             = {_SWEEP_STEP_ANG!r}  "
               f"# the displaced-point sweep's step: dα/dR, dμ/dR")
    out.append("")
    out.append("# The probe's selection (Phase 4).")
    out.append(f"ES_MODE_SELECTION          = {cfg.es_mode_selection!r}")
    # The modes as numbers, read by the config's one reader (the item is
    # text, "3-7, 12"; vibration.md § 4.8).  Only `explicit` reads the
    # list, so only `explicit` has one.
    _explicit = (cfg.explicit_modes if cfg.es_mode_selection == "explicit"
                 else [])
    out.append(f"ES_EXPLICIT_INDICES        = {_explicit!r}  "
               f"# 1-based; read from {cfg.es_explicit_indices!r}")
    out.append(f"FREQ_MIN_CM1               = {cfg.freq_min_cm1!r}")
    out.append(f"FREQ_MAX_CM1               = {cfg.freq_max_cm1!r}")
    out.append(f"ES_N_HOMO_BELOW            = {int(cfg.es_n_homo_below)!r}")
    out.append(f"ES_N_LUMO_ABOVE            = {int(cfg.es_n_lumo_above)!r}")
    out.append("")

    out.append("# Bibliography keys used in the Methods text + inline comments.")
    out.append("# Verified entries live in docs/science/references.bib.")
    out.append(f"{BIBLIOGRAPHY_NAME}          = {list(bibliography_keys)!r}")
    out.append("")
    out.append("# A snapshot of the VibrationConfigView that produced this script,")
    out.append("# round-tripped through plain dict + JSON-safe primitives so")
    out.append("# the value mirrors what lands in spectra.json.config.")
    out.append("# Pretty-printed one key per line so a user opening the script")
    out.append("# can read the actual run parameters without horizontal scroll.")
    # pprint.pformat preserves dict-insertion order with sort_dicts=False
    # so the field order in the script mirrors the dataclass declaration.
    import pprint as _pprint
    _cfg_repr = _pprint.pformat(
        _config_to_jsonable_dict(cfg),
        indent=4, width=80, sort_dicts=False,
    )
    out.append(f"{CONFIG_NAME} = " + _cfg_repr)
    out.append("")
    out.append("# Methods text, verbatim as composed at render time.")
    # Build the triple-quoted string carefully; escape any """ inside.
    escaped = methods_md.replace('"""', "'''")
    out.append(f"{METHODS_NAME} = " + '"""' + escaped + '"""')
    out.append("")
    # Pull the actual molbuilder version from the package metadata so
    # the JSON's provenance.molbuilder_version reflects reality, not
    # a stub string.  Recorded in spectra.json under molbuilder_version
    # for run-provenance auditing (which release rendered this script).
    from .. import __version__ as _MB_VERSION
    out.append(f"{BUILD_NAME} = {_MB_VERSION!r}")
    out.append("")
    return out


def _config_to_jsonable_dict(cfg: "VibrationConfigView") -> dict:
    """Reduce the config a VibrationConfigView adapts to a plain JSON-safe
    dict (provenance payload for spectra.json.config).  Uses
    dataclasses.asdict so new fields land in the snapshot automatically.

    **And the electronic state as RESOLVED** (`electronic_state`,
    `science/chemistry-correctness.md` § 2a): the config holds a blank where
    the charge or the spin was worked out, so the config alone could not
    say what charge this run carried.  The resolved values and
    where each came from ride beside it."""
    import dataclasses
    out = dataclasses.asdict(cfg.config)
    out["electronic_state"] = cfg.state.as_dict()
    return out


# --------------------------------------------------------------------- #
# Build mol                                                             #
# --------------------------------------------------------------------- #


def _emit_build_mol(struct: Structure, cfg: "VibrationConfigView", *,
                    names, positions) -> List[str]:
    """gto.M(...) molecule construction.  The atom geometry is
    inlined as a Python list-of-lists rather than a multi-line
    string so a user can scroll the script and read coordinates
    in Å directly.  ``names`` (`runfiles.RunNames`) name the engine log
    (stages.md § 1.1a consequence 1), exactly as the optimization
    deck's rungs do (`input.run_file_expr`)."""
    out: List[str] = []
    out.append("# ============================================================")
    out.append("#  Build molecule")
    out.append("# ============================================================")
    out.append("t0 = time.time()")
    out.append("print('=== Building the molecule ===')")
    out.append("")
    # Format the atoms as a list of [element, x, y, z].
    out.append("ATOMS = [")
    for el, (x, y, z) in zip(struct.elements, positions):
        out.append(f"    ({el!r:>4s}, {x:14.8f}, {y:14.8f}, {z:14.8f}),")
    out.append("]")
    out.append("")
    # ECP: shared resolver with the optimization deck
    # (`pyscf.ecp.resolve_ecp`).  ``cfg.ecp`` names the ECP and
    # ``cfg.ecp_atoms`` names which elements get it; anything empty on
    # either side means no ECP.  Nothing is auto-picked.
    from .ecp import resolve_ecp
    ecp_chosen = resolve_ecp(struct, cfg.ecp, cfg.ecp_atoms)
    # ECP is resolved ONCE above (`ecp_chosen`) and emitted once below.
    # SYMMETRY: the equilibrium SCF on the CPU runs under the point group
    # (with PCM too; gpu4pyscf's SCF has none), and the Hessian where it is taken from that SCF; a geometry step
    # leaves the group, so the relaxation, every displaced point and a mean
    # field rebuilt for the Hessian run on a copy without it (`_build_mf_at`,
    # below), and the relaxation turns it back on at the geometry it reached
    # (`vibration_deck`, Phase 0; `engines/vibration.md` § 4.2).
    out.append("mol = gto.M(")
    if bool(getattr(cfg, "symmetry", False)):
        out.append("    symmetry   = True,")
    out.append("    atom       = [[a[0], (a[1], a[2], a[3])] for a in ATOMS],")
    out.append("    basis      = BASIS,")
    if ecp_chosen is not None:
        # ONE shape: the resolver returns ``{element: name}``, emitted as
        # a Python dict-literal so PySCF sees a per-element mapping and
        # not a string containing braces (which it rejects as an unknown
        # ECP name).
        out.append(f"    ecp        = {dict(ecp_chosen)!r},")
    if getattr(cfg, "log_file", False):
        # The engine's own verbose log, named like the optimization
        # deck names its rungs' -- THE STAGE'S NAMES NAME IT
        # (`input.run_file_expr`).
        from .input import ROLE_LOG, run_file_expr
        out.append(f"    output     = str(_mb_outfile("
                   f"{run_file_expr(names, ROLE_LOG)})),")
    out.append("    verbose    = VERBOSE,")
    out.append("    max_memory = MAX_MEMORY_MB,")
    out.append("    unit       = 'Angstrom',")
    # THE ELECTRONIC STATE's values, each with where it came from
    # (`science/chemistry-correctness.md` § 2a, ES2).
    _st = cfg.state
    out.append(f"    charge     = {_st.net_charge.value},   "
               f"# {_st.net_charge.said}")
    out.append(f"    spin       = {_st.unpaired_electrons.value},   # 2S -- "
               f"{_st.unpaired_electrons.said}")
    out.append(")")
    out.append("ELEMENTS    = [a[0] for a in ATOMS]")
    out.append("N_ATOMS     = mol.natm")
    # THE MASSES, STATED BY MOLBUILDER (`engines/vibration.md` I3): every
    # atom's isotope-averaged weight, `chemistry.atomic_mass`, written here
    # at prep -- what the harmonic path weights by and the result states.
    from ..chemistry import atomic_mass
    _masses = ", ".join(repr(float(atomic_mass(el))) for el in struct.elements)
    out.append("# ONE mass array, stated by molbuilder at prep: every atom's")
    out.append("# isotope-averaged standard weight (H=1.008, Cl=35.45) -- the")
    out.append("# masses the harmonic path weights by and the result states")
    out.append("# (equilibrium.masses_amu).  PySCF's own thermo.thermo() takes")
    out.append("# no mass argument and reads mol.atom_mass_list(isotope_avg=")
    out.append("# True), so the two are checked to be the same before anything")
    out.append("# is computed: two tables, one convention, or no run.")
    out.append(f"MASSES_AMU  = np.asarray([{_masses}], dtype=float)")
    out.append("_mb_pyscf_masses = np.asarray(mol.atom_mass_list(isotope_avg=True),")
    out.append("                              dtype=float)")
    out.append("if (_mb_pyscf_masses.shape != MASSES_AMU.shape")
    out.append("        or not np.allclose(_mb_pyscf_masses, MASSES_AMU,")
    out.append("                           rtol=0.0, atol=1e-6)):")
    out.append("    raise RuntimeError(")
    out.append("        f'the masses PySCF uses ({_mb_pyscf_masses.tolist()}) are not '")
    out.append("        f'the ones molbuilder stated ({MASSES_AMU.tolist()}) -- '")
    out.append("        f'its thermochemistry would weight by other masses than '")
    out.append("        f'the modes (engines/vibration.md I3)')")
    out.append("")
    return out


# --------------------------------------------------------------------- #
# Frozen mask                                                           #
# --------------------------------------------------------------------- #


def _emit_frozen_mask() -> List[str]:
    """The held atoms as the structure gives them, and the free atoms from
    the one rule (`atom_permutation.free_atoms`, imported from
    ``mb_pyscf.pyz``; `engines/vibration.md` § 4.5) -- the list the Hessian,
    the infrared and Raman derivatives and the result's rows are all taken
    over, so each derivative's rows meet the modes' rows atom for atom.  A
    held index that is no atom is refused there.

    Indices are the ONE selector: the /modify panel resolves element and
    residue picks to indices before they reach the structure's label
    store."""
    out: List[str] = []
    out.append("# ============================================================")
    out.append("#  Frozen-atom mask")
    out.append("# ============================================================")
    out.append("FROZEN_ATOM_IDXS = sorted(set(int(i) for i in FROZEN_INDICES_USER))")
    out.append("FREE_ATOM_IDXS   = _mb_free_atoms(N_ATOMS, FROZEN_ATOM_IDXS)")
    out.append("N_FREE           = len(FREE_ATOM_IDXS)")
    out.append("print(f'Atoms: {N_ATOMS} total, {N_FREE} free, "
               "{len(FROZEN_ATOM_IDXS)} frozen')")
    out.append("")
    return out


# --------------------------------------------------------------------- #
# Initial state (Setup-complete)                                        #
# --------------------------------------------------------------------- #


def _emit_initial_state() -> List[str]:
    """Initialise the in-memory SpectraResults-shape dict and write the
    first checkpoint, every phase still to come -- the equilibrium SCF
    opens the frequencies' phase (`engines/vibration.md` § 4.9)."""
    out: List[str] = []
    out.append("# ============================================================")
    out.append("#  Initial state -- write before any heavy compute")
    out.append("# ============================================================")
    out.append("# Live-watch picks this up immediately so the UI can show the")
    out.append("# input geometry + 'about to run' phase status.")
    out.append("# Read pyscf's installed version from packaging metadata --")
    out.append("# more reliable than getattr(pyscf, '__version__') because")
    out.append("# some environments drop dunders during repackaging.")
    out.append("try:")
    out.append("    from importlib.metadata import version as _pkg_version")
    out.append("    ENGINE_VERSION = _pkg_version('pyscf')")
    out.append("except Exception:")
    out.append("    import pyscf as _pyscf")
    out.append("    ENGINE_VERSION = getattr(_pyscf, '__version__', '?')")
    out.append("")
    # THE RESULT'S SHAPE, FROM THE FIRST WRITE (`engines/vibration.md` § 6.5):
    # the one record's own (`spectra.results.SpectraResults`), which the SIESTA
    # finish builds too, so the file reads from its first write, during the
    # relaxation, as § 4.2 promises.  The script fills it phase by phase.
    out.append("state = _mb_SpectraResults(")
    out.append(f"    schema_version={RESULT_VERSION_NAME},")
    out.append("    engine='pyscf',")
    out.append("    engine_version=ENGINE_VERSION,")
    out.append(f"    molbuilder_version={BUILD_NAME},")
    # THE RUN'S ONE CLOCK (`runrecord.stamp`): UTC, to the second, Z -- the
    # spelling every record of the run is stamped with (vibration.md 6.2).
    out.append("    timestamp=_mb_stamp(),")
    out.append("    n_atoms_total=N_ATOMS,")
    out.append("    free_atom_idxs=FREE_ATOM_IDXS,")
    # THE HELD ATOMS, as their own list until a geometry exists; the
    # structure states them from the equilibrium write on
    # (engines/vibration.md § 6.10, part 2).
    out.append("    frozen_atom_idxs=FROZEN_ATOM_IDXS,")
    # LISTED BY USER INDEX, its engine index the same -- PySCF sorts nothing
    # (`model/atom-index.md` § 5.2, F2: a result for the user).
    out.append("    atom_index_map=_mb_AtomIndexMap.of_engine_record("
               "None, N_ATOMS).as_listed_by_user().to_dict(),")
    out.append("    equilibrium_scf_eh=None,")
    out.append("    equilibrium_mo_energies_eh=None,")
    out.append("    equilibrium_homo_idx=None,")
    out.append("    modes=[],")
    out.append("    selected_mode_idxs_1based=[],")
    out.append(f"    config={CONFIG_NAME},")
    out.append(f"    methods_text={METHODS_NAME},")
    out.append(f"    bibliography_keys={BIBLIOGRAPHY_NAME},")
    out.append("    phase_frequencies=PHASE_EMPTY,")
    # THE RELAXATION IS A TRACKED PHASE; one the description never asked for
    # -- the structure stated relaxed -- is `not requested` from the first
    # write (vibration.md 4.9).
    out.append("    phase_relaxation=(PHASE_NOT_REQUESTED if ALREADY_RELAXED "
               "else PHASE_EMPTY),")
    # THE ONE SHAPE both writers state (`spectra.results.relaxation_block`).
    out.append("    relaxation=_mb_relaxation_block(")
    out.append("        enabled=(not ALREADY_RELAXED),")
    out.append("        already_relaxed=ALREADY_RELAXED),")
    out.append("    phase_raman=(PHASE_EMPTY if COMPUTE_RAMAN else PHASE_NOT_REQUESTED),")
    out.append("    phase_ir=(PHASE_EMPTY if COMPUTE_IR else PHASE_NOT_REQUESTED),")
    out.append("    phase_es=(PHASE_EMPTY if ES_MODE_SELECTION != 'skip' else PHASE_NOT_REQUESTED),")
    # THE ROUTE WORDS, written from their one home at render
    # (`spectra.results.ROUTE_*`), as the phase words are.
    out.append(f"    ir_route={ROUTE_NONE!r},")
    out.append(f"    raman_route={ROUTE_NONE!r},")
    out.append("    # Runtime facts collected by the deck's runtime-facts")
    out.append("    # and GPU-probe blocks (n_threads, gpu name, etc.).  Visible")
    out.append("    # on the /results page so users can verify the run")
    out.append("    # actually used the resources they expected.")
    out.append(f"    runtime_info=dict({RUNTIME_NAME}),")
    out.append(").to_dict()")
    out.append("_mb_write_spectra_payload(state, JSON_PATH)")
    out.append("")
    return out


# --------------------------------------------------------------------- #
# Equilibrium SCF                                                       #
# --------------------------------------------------------------------- #


def _emit_equilibrium_scf(cfg: "VibrationConfigView", names) -> List[str]:
    """Run the SCF at the input geometry; populate the
    equilibrium sub-dict of state and write the first JSON
    checkpoint."""
    scf_class = cfg.scf_class        # THE one composition (layout.scf_class)

    out: List[str] = []
    out.append("# ============================================================")
    out.append("#  Phase 1: the equilibrium SCF")
    out.append("# ============================================================")
    out.append("print('=== Phase 1: the equilibrium SCF ===')")
    if cfg.is_dft:
        # _dft is gpu4pyscf.dft when USE_GPU AND the import succeeded;
        # plain pyscf.dft otherwise.  Same RKS / UKS class names in
        # both, so the rest of the SCF setup is identical.
        out.append(f"mf = _dft.{scf_class}(mol)")
    else:
        out.append(f"mf = _scf.{scf_class}(mol)")
    # Every method: the dispersion correction applies to Hartree-Fock too.
    out.append("mf = _mb_configure_theory(mf)   # the one spelling (§ 7a)")
    out.append("if DENSITY_FIT:")
    out.append("    mf = mf.density_fit(**_MB_DF_KW)")
    out.append("mf = _mb_apply_solvent(mf)")
    out.append("mf = _mb_configure_scf(mf)")
    # Hard-SCF hint when an open-shell metal is present -- the one wording
    # (`pyscf/layout.hard_scf_hint`), shared with the optimization deck.
    from .layout import hard_scf_hint
    out += hard_scf_hint(cfg.state)
    # Site extras per the § 7a role table: checkpoint write and the
    # Newton wrap ride the EQUILIBRIUM mf only (render-time branches
    # on the config -- self-documenting in the emitted text).
    if getattr(cfg, "chkfile", False):
        from .input import PYSCF_CHK, run_file_expr
        from .layout import keyword
        out.append(f'{keyword("chkfile")} = '
                   f'_mb_outfile({run_file_expr(names, PYSCF_CHK)})')
    if getattr(cfg, "scf_soscf", False):
        out.append("# Second-order SCF (engines/pyscf.md § 7): Newton solver;")
        out.append("# DIIS/damp stop applying under it, by design.")
        from .layout import keyword
        out.append(f"mf = {keyword('scf_soscf')}()")
    # THE RECORD, before the equilibrium SCF runs (`model/parse.md` § 5d.3a):
    # every item this kind carries, what it was set to and what the live
    # objects hold -- the optimization deck's own emitter, so the two decks
    # cannot record differently.
    from .input import emit_effective_parameters
    out.extend(emit_effective_parameters(cfg,
                                          calculation="vibration",
                                          state=cfg.state))
    out.append("E_eq = mf.kernel()")
    out.append("if not mf.converged:")
    # The equilibrium SCF halts UNCONDITIONALLY on non-convergence:
    # on_nonconvergence
    # is the RELAXATION's policy (its catalogue help says so: what to do
    # when geomeTRIC's criteria are not met), and no policy makes an
    # unconverged equilibrium density acceptable HERE -- the Hessian,
    # every intensity and the thermochemistry are read from it.
    # AN ERROR, as PySCF's own failures are and the relaxation's stop is
    # (`engines/pyscf.md` § 3): a `SystemExit` reaches no `excepthook`, so the
    # progress log would close as a clean end and the run read failed with
    # no reason.
    out.append("    raise RuntimeError(")
    out.append("        f'the equilibrium SCF did not converge (E={E_eq!r}); '")
    out.append("        f'increase scf_max_cycle or revisit '")
    out.append("        f'the input geometry'")
    out.append("    )")
    out.append("MO_ENERGIES_EQ = _mb_as_numpy(mf.mo_energy).copy()")
    # THE HOMO RULE IS IMPORTED, NOT RETYPED (from mb_pyscf.pyz): an index
    # molbuilder derives from PySCF's occupations, which the level diagram
    # and its gap are drawn around, where one off reads as another answer --
    # so one implementation runs and is the one the tests call
    # (`spectra.pyscf_vibration.homo_index`, `engines/vibration.md` § 6.4).
    out.append("HOMO_IDX = _mb_homo_index(_mb_as_numpy(mf.mo_occ))")
    out.append("")
    out.append("state['equilibrium'] = _mb_equilibrium_block(")
    out.append("    float(E_eq), _mb_finite_or_none(MO_ENERGIES_EQ), HOMO_IDX,")
    out.append("    MASSES_AMU.tolist())")
    out.append("# THE STRUCTURE THE RESULT STATES (engines/vibration.md § 6.10, part 1): the")
    out.append("# geometry the Hessian is taken at -- the relaxed one when this deck")
    out.append("# relaxed, the input otherwise (COORDS_EQ_ANG is rebound by the")
    out.append("# relaxation) -- with the run's own sidecar payload applied whole: the")
    out.append("# labels, the held atoms, the box.  The viewer animates modes from it,")
    out.append("# and a mode's eigenvectors belong to THIS geometry, not the input's.")
    out.append("# The held atoms are its label from here on.")
    out.append("state['structure'] = _mb_equilibrium_structure(")
    from .script_input import SIDECAR_NAME
    out.append(f"    ELEMENTS, COORDS_EQ_ANG, {SIDECAR_NAME})")
    out.append("state.pop('frozen_atom_idxs', None)")
    out.append("# THE EQUILIBRIUM SCF OPENS THE FREQUENCIES' PHASE, which the")
    out.append("# harmonic analysis closes (engines/vibration.md 4.9).")
    out.append("state['phase_frequencies'] = PHASE_RUNNING")
    out.append("_mb_write_spectra_payload(state, JSON_PATH)")
    out.append("print(f'Equilibrium SCF: E = {E_eq:.10f} Ha; HOMO index = {HOMO_IDX}')")
    out.append("")
    return out


# --------------------------------------------------------------------- #
# Phase 2 -- the Hessian                                                #
# --------------------------------------------------------------------- #


def _emit_gpu_coverage_probe() -> List[str]:
    """Whether gpu4pyscf takes the analytic Hessian of this SCF's class --
    the one thing Phase 2 asks of the GPU (`engines/vibration.md` § 4.4).

      _GPU_HAS_HESSIAN
          True if and only if ``mf.Hessian()`` returns a gpu4pyscf-
          backed object for THIS SCF type.  We check the class's
          module because ``hasattr(mf, 'Hessian')`` is True even
          when gpu4pyscf only inherits pyscf's CPU implementation
          (which would TypeError on CuPy mo_coeff downstream).

    The polarizability is no question here: the Raman sweep calls PySCF's
    CPU one, by choice (`engines/pyscf.md` § 2a), so it is no gap of the
    device.  When ``_USING_GPU`` is False the probe is a no-op (False,
    nothing said).  The probe itself is cheap -- constructing a Hessian
    object does no compute.
    """
    out: List[str] = []
    out.append("")
    out.append("# ============================================================")
    out.append("#  GPU coverage probe: does gpu4pyscf take this SCF's Hessian?")
    out.append("# ============================================================")
    out.append("# Rather than a table of which SCF classes gpu4pyscf's analytic")
    out.append("# Hessian covers, the mean field is asked after its SCF: a Hessian")
    out.append("# object from a gpu4pyscf module runs on the GPU; otherwise Phase 2")
    out.append("# takes the Hessian on the CPU.")
    out.append("_GPU_HAS_HESSIAN = False")
    out.append("if _USING_GPU:")
    out.append("    try:")
    out.append("        _h_probe = mf.Hessian()")
    out.append("        _GPU_HAS_HESSIAN = (")
    out.append("            type(_h_probe).__module__.startswith('gpu4pyscf')")
    out.append("        )")
    out.append("    except (AttributeError, NotImplementedError):")
    out.append("        _GPU_HAS_HESSIAN = False")
    out.append("    print('GPU: gpu4pyscf ' + ('takes' if _GPU_HAS_HESSIAN else "
               "'takes no') + ' analytic Hessian of ' + SCF_CLASS)")
    out.append("")
    return out


def _emit_hessian_block() -> List[str]:
    """Phase 2: the analytic Hessian -> the modes as the result states them.

    WHAT IT COVERS is decided once, by the one decider both routes and the
    reader ask (`spectra.results.hessian_scope_of`, `engines/vibration.md`
    § 4.4): ``HESSIAN_SCOPE``, which the mean field, the Hessian and the
    record all read.  THE MEAN FIELD IT IS TAKEN FROM, rebuilt at most
    once: with atoms held, the reduced route's -- on the CPU, without
    density fitting, since neither PySCF's density-fitted Hessian nor
    gpu4pyscf's takes a list of atoms; with none held, the SCF's own, or the
    CPU's where the GPU's gpu4pyscf takes no Hessian of its class
    (:func:`_emit_gpu_coverage_probe`).  The Hessian over that scope and the
    infrared's route come from the one function that produces both
    (`spectra.pyscf_vibration.dipole_derivatives`).

    Free and held atoms take the SAME path after it, through the one
    assembly both routes call (`spectra.results.result_modes`, imported from
    ``mb_pyscf.pyz``; `engines/vibration.md` § 4.5): `vibrational_modes`
    keeps the free-free block of the true Hessian, mass-weights it, and
    diagonalises it in the complement of the whole-body motions that
    survive holding the frozen set -- six or five for a free molecule,
    fewer or none with atoms held, decided by a rank and never by a table
    -- and the steps after it give each mode's record, the removed motions
    and the force constants.  Exactly ``3 * N_FREE - N_RIGID`` modes come
    out and every one is a vibration (science/normal-modes.md R2-R4).  The
    script writes them and keeps what its later phases read: the canonical
    modes (``NORM_MODES_CANONICAL``, the infrared and Raman projections),
    the modes' rows (``modes_payload``), the rigid count (``N_RIGID``) and
    the eigenvalues the thermochemistry's RRHO takes (``_MODES``).
    """
    out: List[str] = []
    out.append("# ============================================================")
    out.append("#  Phase 2: the Hessian -> frequencies + eigenvectors")
    out.append("# ============================================================")
    out.append("print('=== Phase 2: the analytic Hessian ===')")
    out.append("# WHAT THE HESSIAN COVERS, decided once by the one decider both routes")
    out.append("# and the reader ask (spectra.results.hessian_scope_of): 'free', the")
    out.append("# free atoms only (atoms are held); 'all', every atom.  The mean field,")
    out.append("# the Hessian and the record below all read this answer.")
    out.append("HESSIAN_SCOPE = _mb_hessian_scope_of(FROZEN_ATOM_IDXS)")
    out.append("# THE MEAN FIELD THE HESSIAN IS TAKEN FROM (engines/vibration.md 4.4),")
    out.append("# rebuilt at most once.  Atoms held: the reduced route's, on the CPU")
    out.append("# and without density fitting -- PySCF's density-fitted Hessian takes")
    out.append("# no atom list, and gpu4pyscf's takes only every atom.  None held: the")
    out.append("# SCF's own, or the CPU's where gpu4pyscf takes no Hessian of its class.")
    out.append("_HESSIAN_ON_CPU = _USING_GPU and (HESSIAN_SCOPE == 'free'")
    out.append("                                  or not _GPU_HAS_HESSIAN)")
    out.append("HESSIAN_DENSITY_FIT = bool(DENSITY_FIT) and HESSIAN_SCOPE == 'all'")
    out.append("if _HESSIAN_ON_CPU or HESSIAN_DENSITY_FIT != bool(DENSITY_FIT):")
    out.append("    print('  rebuilding the mean field for the Hessian'")
    out.append("          + (' on the CPU' if _HESSIAN_ON_CPU else '')")
    out.append("          + ('' if HESSIAN_DENSITY_FIT else ' without density fitting'))")
    out.append(f"    {_SITE} = \"the Hessian's mean field\"")
    out.append("    _mf_for_hess = _build_mf_at(COORDS_EQ_ANG,")
    out.append("                                density_fit=HESSIAN_DENSITY_FIT,")
    out.append(f"                                force_cpu=True, site={_SITE})")
    out.append("else:")
    out.append("    _mf_for_hess = mf")
    out.append("")
    # THE REPAIR the run names for a missing package, held in the deck's
    # words (`script_input.WORDS_NAME`), one key: the analytic infrared's
    # absence here, the polarizability's in Phase 3.
    repair = f"{WORDS_NAME}['pyscf_repair']"
    out.append(f"{repair} = {pyscf_repair_command()!r}")
    out.append("# THE HESSIAN OVER THAT SCOPE AND THE INFRARED'S ROUTE, from the one")
    out.append("# function that produces both (engines/vibration.md 4.4, 4.6): dmu/dR")
    out.append("# beside the Hessian where the analytic route runs -- infrared the only")
    out.append("# strength asked, no atom held, the env holding pyscf.prop.infrared --")
    out.append("# else the sweep's finite differences where infrared is asked, none")
    out.append("# where it is not.")
    out.append("_HESS_RAW, DMU_DR, IR_ROUTE = _mb_dipole_derivatives(")
    out.append("    _mf_for_hess, FREE_ATOM_IDXS, hessian_scope=HESSIAN_SCOPE,")
    out.append("    compute_ir=COMPUTE_IR, compute_raman=COMPUTE_RAMAN,")
    out.append(f"    repair={repair})")
    out.append("HESS = _mb_as_numpy(_HESS_RAW)")
    out.append("# What the Hessian covered, recorded for the reader and the Methods text.")
    out.append("state['hessian_scope'] = HESSIAN_SCOPE")
    out.append("state['n_atoms_in_hessian'] = int(N_FREE)")
    out.append("state['hessian_density_fit'] = HESSIAN_DENSITY_FIT")
    out.append("print(f'  Hessian scope: {HESSIAN_SCOPE} ({N_FREE} of {N_ATOMS} atoms)')")
    out.append("state['ir_route'] = IR_ROUTE")
    out.append(f"if IR_ROUTE == {ROUTE_FINITE_DIFFERENCE!r}:")
    out.append("    # The step belongs to the RESULT, not to whichever block")
    out.append("    # happened to spend it: the one sweep takes it, the dipole read")
    out.append("    # alone or riding the polarizability's points, and a Methods")
    out.append("    # section quoting a finite-difference derivative has to state it.")
    out.append("    state['ir_fd_step_ang'] = SWEEP_STEP_ANG")
    out.append("print(f'  IR dipole-derivative route: {IR_ROUTE}')")
    out.append("# HESS shape: (n_atoms, n_atoms, 3, 3) in Hartree / Bohr².")
    out.append("")
    out.append("# Both routes' one assembly of the modes (spectra.results.result_modes, "
               "engines/vibration.md 4.5).")
    out.append("_MODES = _mb_result_modes(HESS, MASSES_AMU, COORDS_EQ_ANG,")
    out.append("                          FROZEN_ATOM_IDXS, AXIS_KIND,")
    out.append("                          species=ELEMENTS)")
    out.append("N_RIGID = _MODES.removed_motions['count']")
    out.append("NORM_MODES_CANONICAL = _MODES.eigenvectors_canonical")
    out.append("modes_payload = [_m.to_dict() for _m in _MODES.modes]")
    out.append("print(f'  whole-body motions removed before diagonalising: {N_RIGID}; '")
    out.append("      f'{len(modes_payload)} modes = 3*{N_FREE} - {N_RIGID}')")
    out.append("state['modes'] = modes_payload")
    out.append("state['removed_motions'] = _MODES.removed_motions")
    out.append("state['degenerate_sets'] = _MODES.degenerate_sets")
    out.append(f"state[{FORCE_CONSTANTS_KEY!r}] = "
               "_MODES.hessian_eh_per_bohr2.tolist()")
    out.append("state['phase_frequencies'] = PHASE_COMPLETE")
    out.append("_mb_write_spectra_payload(state, JSON_PATH)")
    out.append("print(f'Phase 2 done: {len(modes_payload)} modes; "
               "{sum(_m.has_imag for _m in _MODES.modes)} imaginary')")
    out.append("")
    return out


# --------------------------------------------------------------------- #
# The mean fields at other geometries -- every phase's                  #
# --------------------------------------------------------------------- #


def _emit_displaced_scf_helpers(cfg: "VibrationConfigView") -> List[str]:
    """COORDS_EQ_ANG + _build_mf_at -- the mean field at a geometry, which
    the relaxation's first step, the Hessian's rebuilt mean field (Phase 2),
    the displaced-point sweep (Phase 3) and the probe's nodes (Phase 4) all
    build.  Emitted ONCE per script, before the relaxation, so the names
    exist whichever phase runs."""
    out: List[str] = []
    out.append("# ============================================================")
    out.append("#  The mean field at a geometry -- every phase's")
    out.append("# ============================================================")
    out.append("# Equilibrium coords (Å): the input's, rebound by the relaxation;")
    out.append("# the geometry the sweep (Phase 3) and the probe (Phase 4) push.")
    out.append("COORDS_EQ_ANG = np.asarray([[a[1], a[2], a[3]] for a in ATOMS])")
    out.append("")
    out.append("def _build_mf_at(coords, *, density_fit=None, force_cpu=False,")
    out.append("                 must_converge=True, site=None):")
    out.append("    '''Re-build mol at new coords + reconverge SCF.")
    out.append("")
    out.append("    density_fit=None  -> follow the global DENSITY_FIT flag.")
    out.append("    density_fit=False -> force the non-DF code path: PySCF's")
    out.append("                         density-fitted Hessian takes no atom")
    out.append("                         list, and pyscf-properties has no")
    out.append("                         density-fitted polarizability.")
    out.append("    density_fit=True  -> force DF on regardless of global.")
    out.append("    force_cpu=True    -> use stock PySCF even when _USING_GPU is True:")
    out.append("                         the reduced Hessian (gpu4pyscf's takes")
    out.append("                         every atom only) and the polarizability")
    out.append("                         (molbuilder calls PySCF's CPU one).")
    out.append("    must_converge=False -> hand back an SCF that did not converge,")
    out.append("                         for the probe, which records its node")
    out.append("                         as failed and goes on (vibration.md")
    out.append("                         4.8); the sweep's every point enters")
    out.append("                         one derivative, so it stops.")
    out.append("    site              -> which SCF this is, said when it stops --")
    out.append(f"                         the deck's words, {_SITE}.'''")
    # THE WALL (`engines/pyscf.md` § 3.9): past the deadline, no displaced
    # SCF starts -- a spectrum half computed is no result, so the run ends
    # with the reason and a launch runs it again.
    out.append("    _mb_stop_if_past_wall(_MB_WALL_DEADLINE)")
    out.append("    _mol_new = mol.copy()")
    out.append("    # displacements leave the point group; re-symmetrization")
    out.append("    # would reorient the frame under the derivative (probed:")
    out.append("    # C2v -> Cs on a 0.005 A displacement).  Always off here.")
    out.append("    _mol_new.symmetry = False")
    out.append("    _mol_new.atom = [[ELEMENTS[_i], tuple(coords[_i])]")
    out.append("                     for _i in range(N_ATOMS)]")
    out.append("    _mol_new.unit = 'Angstrom'")
    out.append("    _mol_new.build(dump_input=False)   # engines/pyscf.md § 3, (2)")
    # THE METHOD IS A RENDER-TIME FACT, so only the live arm is
    # emitted: the DFT arm references `dft`, which exists only on DFT
    # decks.
    if cfg.is_dft:
        out.append("    # _dft is gpu4pyscf when _USING_GPU else stock pyscf;")
        out.append("    # force_cpu overrides to stock pyscf regardless.")
        out.append("    _dft_mod = dft if force_cpu else _dft")
        out.append("    _cls = getattr(_dft_mod, SCF_CLASS)")
        out.append("    _mf2 = _cls(_mol_new)")
    else:
        out.append("    _scf_mod = scf if force_cpu else _scf")
        out.append("    _cls = getattr(_scf_mod, SCF_CLASS)")
        out.append("    _mf2 = _cls(_mol_new)")
    out.append("    _mf2 = _mb_configure_theory(_mf2)  # the one spelling (§ 7a)")
    out.append("    _use_df = DENSITY_FIT if density_fit is None else density_fit")
    out.append("    if _use_df:")
    out.append("        _mf2 = _mf2.density_fit(**_MB_DF_KW)")
    out.append("    _mf2 = _mb_apply_solvent(_mf2)")
    out.append("    # The one SCF dresser (pyscf.md § 7a): the displaced and")
    out.append("    # relaxation cycles run the same machinery the equilibrium")
    out.append("    # one does -- init guess, level shift, damping, DIIS.")
    out.append("    _mf2 = _mb_configure_scf(_mf2)")
    out.append("    _mf2.kernel()")
    # AN ERROR naming the SCF that stopped the run, as PySCF's own failures
    # are (`engines/pyscf.md` § 3): a `SystemExit` reaches no `excepthook`.
    out.append("    if must_converge and not _mf2.converged:")
    out.append("        raise RuntimeError(f'the SCF of {site} did not converge: '")
    out.append("                           f'increase scf_max_cycle or revisit '")
    out.append("                           f'the geometry')")
    out.append("    return _mf2")
    out.append("")
    return out


def _emit_ir_projection() -> List[str]:
    """Per-mode IR intensity (km/mol) from the dipole-moment derivative
    ``DMU_DR`` -- analytic from Phase 2, or the displaced-point sweep's.

    TWO composers emit this block: ``_emit_raman_block`` (after the Raman
    activity loop, the dipole riding its sweep) and the infrared-only arm
    (``vibration_deck._vib_ir_only_block``).  Either way it relies on
    ``DMU_DR``, ``modes_payload`` and ``NORM_MODES_CANONICAL`` -- the last
    defined by the Hessian block on every path -- already being in scope.
    What is validated of the numbers: `engines/vibration.md` § 4.6 and
    `science/normal-modes.md` § 4a.7.
    """
    out: List[str] = []
    out.append("")
    out.append("# ----- IR intensities -----")
    out.append("# Each mode's dipole change dμ/dQ_n (a 3-vector, D/(Å·amu½)), and its")
    out.append("# orientation average, the stored intensity: "
               f"{IR_KM_MOL_PER_D2_A2_AMU:g} km/mol")
    out.append("# per (D/Å)²/amu times |dμ/dQ_n|² -- the constant and its derivation")
    out.append("# science/vibrational-optical-response.md 2.3, the formula's one home")
    out.append("# spectra.activity.ir_strength_km_mol, from the bundle.")
    out.append("#")
    out.append("# Charged molecules: mf.dip_moment() takes the dipole about the")
    out.append("# fixed point (0, 0, 0) (pyscf/scf/hf.py: 'By default, the point")
    out.append("# (0, 0, 0) is used'), so dμ/dR_k is the same from any fixed")
    out.append("# origin.  With no atom held every vibration keeps the centre of")
    out.append("# mass still; with atoms held an ion's dμ/dQ includes q·dR_cm/dQ,")
    out.append("# the net charge's own motion.")
    out.append("for _n in range(len(modes_payload)):")
    out.append("    _L_canonical = NORM_MODES_CANONICAL[_n]")
    out.append("    # dμ/dQ_n, a 3-vector: DMU_DR summed over its k (atom) and α")
    out.append("    # (direction) axes weighted by L_canonical -- the one projection")
    out.append("    # of a derivative onto a mode (vibration.projected_on_mode).")
    out.append("    _dmudq = _mb_projected_on_mode(DMU_DR, _L_canonical)")
    out.append("    _ir_intensity = _mb_ir_strength_km_mol(_dmudq)")
    out.append("    modes_payload[_n]['ir_intensity_km_mol'] = _ir_intensity")
    out.append("    # THE VECTOR ITSELF, beside its orientation average: every light")
    out.append("    # direction's strength is computed from it, a molecule held in one")
    out.append("    # orientation read along the light (engines/vibration.md 4.6).")
    out.append("    modes_payload[_n]['dipole_derivative_d_per_ang_amu12'] = (")
    out.append("        [float(_x) for _x in _dmudq])")
    return out


def _emit_displacement_sweep(*, polarizability: bool, dipole: bool,
                             indent: str = "") -> List[str]:
    """THE ONE DISPLACED-POINT SWEEP (`engines/vibration.md` § 4.6): every
    free Cartesian coordinate pushed ±``SWEEP_STEP_ANG``, an SCF at each
    point, and the central difference of what each point is read for --
    the polarizability (``DALPHA_DR``, Raman) and the dipole (``DMU_DR``,
    the infrared by finite differences) -- the same points for both.
    Emitted by the Raman block (the dipole riding along when infrared is
    asked) and the infrared-only arm (``vibration_deck._vib_ir_only_block``,
    the dipole alone).  A point read for its polarizability is built as
    :data:`_POLARIZABILITY_BUILD` says; a point read for its dipole alone,
    as the run's every SCF is.  Each point's SCF is named, should it stop,
    by its atom as every message names one (`structure.atom_words`, imported
    from ``mb_pyscf.pyz``) and the push, in the deck's words (:data:`_SITE`).
    ``indent`` places the lines inside the caller's block."""
    build = (f"{_POLARIZABILITY_BUILD}, " if polarizability else "")
    out: List[str] = []
    if polarizability:
        out += ["def _polarizability(_mf):",
                "    '''Static dipole polarizability at the converged mf, "
                "in Bohr^3.'''",
                "    return _mb_as_numpy(_mf.Polarizability().polarizability())",
                ""]
    if dipole:
        out += ["def _dipole_debye(_mf):",
                "    '''Dipole moment in Debye at the converged mf.'''",
                "    # unit='Debye' passed explicitly so a PySCF that flips the",
                "    # default cannot change the units; verbose=0 suppresses the",
                "    # per-call print -- the mf is converged, so this is one",
                "    # integral, not another SCF.",
                "    return _mb_as_numpy(_mf.dip_moment(unit='Debye', verbose=0))",
                ""]
    out += ["# Every free Cartesian coordinate pushed +-SWEEP_STEP_ANG, an SCF",
            "# at each point, and the central difference of what each is read for."]
    if polarizability:
        out.append("DALPHA_DR = np.zeros((N_FREE, 3, 3, 3))   # (k, alpha_dir, i, j)")
    if dipole:
        out.append("DMU_DR = np.zeros((N_FREE, 3, 3))          # (k, alpha_dir, i), D/Å")
    out += [
        "for _k, _atom in enumerate(FREE_ATOM_IDXS):",
        f"    {_SWEEP_ATOM} = _mb_atom_words(_atom, ELEMENTS)",
        "    for _a in range(3):",
        "        _coords_p = np.array(COORDS_EQ_ANG, dtype=float)",
        "        _coords_m = np.array(COORDS_EQ_ANG, dtype=float)",
        "        _coords_p[_atom, _a] += SWEEP_STEP_ANG",
        "        _coords_m[_atom, _a] -= SWEEP_STEP_ANG",
        f"        {_SITE} = f\"{{{_SWEEP_ATOM}}} pushed +{{'xyz'[_a]}}\"",
        f"        _mfp = _build_mf_at(_coords_p, {build}site={_SITE})",
        f"        {_SITE} = f\"{{{_SWEEP_ATOM}}} pushed -{{'xyz'[_a]}}\"",
        f"        _mfm = _build_mf_at(_coords_m, {build}site={_SITE})",
    ]
    if polarizability:
        out.append("        DALPHA_DR[_k, _a] = ((_polarizability(_mfp) - "
                   "_polarizability(_mfm))")
        out.append("                             / (2.0 * SWEEP_STEP_ANG))")
    if dipole:
        out.append("        DMU_DR[_k, _a, :] = ((_dipole_debye(_mfp) - "
                   "_dipole_debye(_mfm))")
        out.append("                             / (2.0 * SWEEP_STEP_ANG))")
    out.append(f"    print(f\"  sweep: {{{_SWEEP_ATOM}}} done "
               "({_k + 1}/{N_FREE})\")")
    return [f"{indent}{line}" if line else "" for line in out]


def _emit_raman_block(cfg: "VibrationConfigView") -> List[str]:
    """Phase 3 with Raman asked: the displaced-point sweep's dα/dR_k over
    the free Cartesians (:func:`_emit_displacement_sweep`), projected onto
    the modes, Placzek's activity per mode; the polarizability at the
    equilibrium; and, when ``cfg.compute_ir`` is also True, the dipole read
    at the same points and projected for the infrared -- one integral on a
    converged mean field per point.

    Requires COORDS_EQ_ANG and _build_mf_at from the shared helper block
    (always emitted before this)."""
    out: List[str] = []
    out.append("# ============================================================")
    out.append("#  Phase 3: Raman activities (finite-difference dα/dR)")
    out.append("# ============================================================")
    out.append("# Cost: 6*N_FREE displaced-geometry SCFs (±SWEEP_STEP_ANG along each")
    out.append("# Cartesian direction of each free atom), each from its own initial")
    out.append("# guess as the equilibrium SCF is (engines/pyscf.md 7a), and one more")
    out.append("# at the equilibrium for its polarizability.  The method -- the")
    out.append("# polarizability's central difference projected on each mode, Placzek's")
    out.append("# activity, the unit factor -- is engines/vibration.md 4.6.")
    out.append("print('=== Phase 3: Raman activities ===')")
    out.append("state['phase_raman'] = PHASE_RUNNING")
    if cfg.compute_ir:
        # the dipole rides along the same displaced points (vibration.md 4.9)
        out.append("state['phase_ir'] = PHASE_RUNNING")
    out.append("_mb_write_spectra_payload(state, JSON_PATH)")
    out.append("")
    out.append("# The polarizability is pyscf-properties' analytic CPHF one")
    out.append("# (`mf.Polarizability().polarizability()`), which the PySCF env")
    out.append("# carries -- PySCF's CPU one, without density fitting, so every mean")
    out.append(f"# field read for it is built so ({_POLARIZABILITY_BUILD});")
    out.append("# the Hessian kept its own (DENSITY_FIT).")
    out.append("try:")
    out.append("    import pyscf.prop.polarizability  # noqa: F401")
    out.append("except ImportError:")
    # AN ERROR, as PySCF's own failures are (`engines/pyscf.md` § 3), its
    # remedy the env's one repair, held in the deck's words since Phase 2
    # (`_emit_hessian_block`).
    out.append("    raise RuntimeError(")
    out.append("        f'Raman needs the polarizability of pyscf-properties '")
    out.append("        f'(pyscf.prop.polarizability), which this env lacks -- '")
    out.append("        f'repair the env: '")
    out.append(f"        f\"{{{WORDS_NAME}['pyscf_repair']}}\")")
    out.append("")
    out += _emit_displacement_sweep(polarizability=True,
                                    dipole=bool(cfg.compute_ir))
    out.append("")
    out.append("# THE STATIC POLARIZABILITY AT THE RUN'S GEOMETRY (engines/vibration.md")
    out.append("# 4.6, 6.2): the molecule's own, its mean field built as the sweep's")
    out.append("# are -- one more polarizability calculation; PySCF's in Bohr^3, the")
    out.append("# result's in Angstrom^3 (BOHR_ANGSTROM^3, the one home's).")
    out.append(f"{_SITE} = 'the polarizability at the equilibrium'")
    out.append(f"_mf_eq_pol = _build_mf_at(COORDS_EQ_ANG, {_POLARIZABILITY_BUILD},")
    out.append(f"                          site={_SITE})")
    out.append("state['equilibrium']['polarizability_ang3'] = (")
    out.append("    _polarizability(_mf_eq_pol) * _mb_constants.BOHR_ANGSTROM ** 3")
    out.append(").tolist()")
    out.append("print('  Raman: the polarizability at the equilibrium done')")
    out.append("")
    out.append("# Per-mode Raman activity in Å^4 / amu: Placzek's activity of the")
    out.append("# polarizability's change along the mode, 45 a'² + 7 γ'², taken of the")
    out.append("# change in Å³ per amu½·Å -- the projection onto the canonical mode and")
    out.append("# the formula are engines/vibration.md 4.6; the two invariants written")
    out.append("# out, science/normal-modes.md 4a.1.")
    out.append("def _raman_activity(d_alpha_d_Q):")
    out.append("    '''45 a'² + 7 γ'² of dα/dQ in Å³ per amu½·Å: Å^4/amu.'''")
    out.append("    _a = (d_alpha_d_Q[0, 0] + d_alpha_d_Q[1, 1] +")
    out.append("          d_alpha_d_Q[2, 2]) / 3.0")
    out.append("    _xx, _yy, _zz = (d_alpha_d_Q[0, 0], d_alpha_d_Q[1, 1],")
    out.append("                     d_alpha_d_Q[2, 2])")
    out.append("    _gamma_sq = 0.5 * (")
    out.append("        (_xx - _yy)**2 + (_yy - _zz)**2 + (_zz - _xx)**2")
    out.append("    ) + 3.0 * (d_alpha_d_Q[0, 1]**2 + d_alpha_d_Q[1, 2]**2 +")
    out.append("               d_alpha_d_Q[0, 2]**2)")
    out.append("    return 45.0 * _a**2 + 7.0 * _gamma_sq")
    out.append("")
    out.append("for _n in range(len(modes_payload)):")
    out.append("    # NORM_MODES_CANONICAL is the canonical mass-weighted form")
    out.append("    # (sum_k m_k |L_k|² = 1).  Using the *display* form here")
    out.append("    # would give activities in different units per mode.")
    out.append("    _L_canonical = NORM_MODES_CANONICAL[_n]")
    out.append("    # dα/dQ_n, the polarizability's Cartesian pair (i, j): DALPHA_DR")
    out.append("    # summed over its k (atom) and α (direction) axes, weighted by")
    out.append("    # L_canonical -- the one projection (vibration.projected_on_mode).")
    out.append("    # -- in Å³ per amu½·Å, PySCF's Bohr³ made Å³ by the one constant")
    out.append(f"    # (BOHR_ANGSTROM, the constants module, {PYSCF_BUNDLE}), kept whole")
    out.append("    # for every polarized Raman number (engines/vibration.md 4.6, 6.3),")
    out.append("    # the activity Placzek's invariant of it.")
    out.append("    _dadq = (_mb_projected_on_mode(DALPHA_DR, _L_canonical)")
    out.append("             * _mb_constants.BOHR_ANGSTROM ** 3)")
    out.append("    modes_payload[_n]['polarizability_derivative_ang2_per_amu12'] = _dadq.tolist()")
    out.append("    modes_payload[_n]['raman_activity_a4_amu'] = float(_raman_activity(_dadq))")
    if cfg.compute_ir:
        out.extend(_emit_ir_projection())
    out.append("state['modes'] = modes_payload")
    out.append("state['phase_raman'] = PHASE_COMPLETE")
    if cfg.compute_ir:
        out.append("state['phase_ir'] = PHASE_COMPLETE")
    out.append("# How dalpha/dR was obtained, for the run as a whole -- the one")
    out.append("# Raman route there is, and the step a Methods paragraph must")
    out.append("# quote to be reproducible (SpectraResults.raman_route).")
    out.append(f"state['raman_route'] = {ROUTE_FINITE_DIFFERENCE!r}")
    out.append("state['raman_fd_step_ang'] = SWEEP_STEP_ANG")
    out.append("_mb_write_spectra_payload(state, JSON_PATH)")
    if cfg.compute_ir:
        out.append("print(f'Phase 3 done: Raman + IR for "
                   "{len(modes_payload)} modes')")
    else:
        out.append("print(f'Phase 3 done: Raman activities for "
                   "{len(modes_payload)} modes')")
    out.append("")
    return out


# --------------------------------------------------------------------- #
# Phase 4 -- the probe                                                 #
# --------------------------------------------------------------------- #


def _emit_es_loop() -> List[str]:
    """Per selected mode: an SCF at each node of its thermal state at the
    probe's temperature (`engines/vibration.md` § 4.8,
    `engines/vibration-record.md` § 4), node 0 the equilibrium's -- the orbital
    window, the SCF energy and each window orbital's equilibrium partner at
    each, a node whose SCF does not converge recorded as failed while the rest
    go on."""
    out: List[str] = []
    out.append("# ============================================================")
    out.append("#  Phase 4: per-mode electronic structure at the probe's nodes")
    out.append("# ============================================================")
    out.append("# Cost: PROBE_NODES - 1 SCFs per selected mode, node 0 being the")
    out.append("# equilibrium SCF above.  Output: the orbital window [HOMO -")
    out.append("# ES_N_HOMO_BELOW, LUMO + ES_N_LUMO_ABOVE] and the SCF energy at")
    out.append("# each node, for the electron-vibration coupling and the levels'")
    out.append("# average over the state [Galperin2007, Frederiksen2007].")
    out.append("print('=== Phase 4: the probe -- per-mode electronic structure ===')")
    out.append("state['phase_es'] = PHASE_RUNNING")
    out.append("_mb_write_spectra_payload(state, JSON_PATH)")
    out.append("")
    # Which modes: molbuilder's own selector, imported from mb_pyscf.pyz at
    # the top of the deck (`engines/pyscf.md` § 3).
    out.append("# Which modes get the probe (vibration.md 4.8): molbuilder's")
    out.append("# own selector, imported at the top of this script.")
    out.append("_selected = _mb_select_modes(")
    out.append("    [m['frequency_cm1'] for m in modes_payload], ES_MODE_SELECTION,")
    out.append("    explicit=ES_EXPLICIT_INDICES,")
    out.append("    freq_min_cm1=FREQ_MIN_CM1, freq_max_cm1=FREQ_MAX_CM1)")
    # A listed number that names no mode is dropped by the selector, and
    # said here -- the mode count is known only now -- by the one count of
    # an explicit list the selector asks too (`selection.listed_modes`).
    out.append("_unnamed = _mb_listed_modes(ES_EXPLICIT_INDICES, len(modes_payload))[1]")
    out.append("if _unnamed:")
    out.append("    print(f'  WARN: no mode numbered {_unnamed}; the modes are '")
    out.append("          f'1..{len(modes_payload)}')")
    out.append("state['selected_mode_idxs_1based'] = list(_selected)")
    out.append("")
    out.append("# THE PROBE'S STATE, its record (vibration.probe_state), and the")
    out.append("# equilibrium's window -- node 0 of every mode -- around its HOMO,")
    out.append("# with the orbitals each node's are matched to by overlap.")
    out.append("_PROBE_STATE = _mb_probe_state(PROBE_TEMPERATURE_K)")
    out.append("_mos_eq, _homo_in_eq = _mb_mo_window(MO_ENERGIES_EQ, HOMO_IDX,")
    out.append("                                     ES_N_HOMO_BELOW, ES_N_LUMO_ABOVE)")
    out.append("_n_win = len(_mos_eq)")
    out.append("_lo_eq = HOMO_IDX - _homo_in_eq")
    out.append("_C_EQ = _mb_as_numpy(mf.mo_coeff)")
    out.append("")
    out.append("for _idx_1 in _selected:")
    out.append("    _mode_pos = _idx_1 - 1")
    out.append("    _row = modes_payload[_mode_pos]")
    out.append("    _nu = float(_row['frequency_cm1'])")
    out.append("    # THE NODES: the thermal state's Gauss rule on the mode's")
    out.append("    # oscillator (|nu| for an imaginary mode), in the set's order --")
    out.append("    # the rule a mode's own frame set is made by.")
    out.append("    _q, _w = _mb_probe_rule(_nu, _PROBE_STATE, PROBE_NODES)")
    out.append("    _pattern = _mb_mode_over_atoms(_row['eigenvector_canonical'],")
    out.append("                                   FREE_ATOM_IDXS, N_ATOMS)")
    # THE OUTERMOST MOVE by its one formula, said in its one sentence
    # (`vibration.outermost_move_ang`, `outer_nodes_words`); the coordinate
    # in the unit every page spells (`units.UNIT_ON_A_PAGE`).
    out.append("    _largest = _mb_outermost_move_ang(_q, _pattern)")
    out.append("    _nodes_said = ', '.join(f'{_x:+.4f}' for _x in _q)")
    out.append(f"    print(f'  Mode {{_idx_1}} ({{_nu:.1f}} {_WAVENUMBER_UNIT}) at "
               f"{{PROBE_TEMPERATURE_K:g}} K: '")
    out.append(f"          f'nodes q = {{_nodes_said}} {_Q_UNIT}; '")
    out.append("          + _mb_outer_nodes_words(_largest))")
    # AN IMAGINARY MODE'S PROBE, in the one sentence the probe's views say
    # it in (`vibration.imaginary_probe_words`).
    out.append("    if _row['has_imag']:")
    out.append("        print('  ' + _mb_imaginary_probe_words(_idx_1, _nu))")
    out.append("    _mos = [_mos_eq]")
    out.append("    _scf = [float(E_eq)]")
    out.append("    _match = [list(range(_n_win))]")
    out.append("    for _j in range(1, len(_q)):")
    out.append("        # THE ONE DISPLACEMENT RULE, R0 + Q L, every atom's row of the")
    out.append("        # canonical eigenvector (a held atom's zero).")
    out.append("        _at = _mb_displaced(COORDS_EQ_ANG, _pattern, float(_q[_j]))")
    out.append("        # AN SCF THAT FAILS AT A NODE -- does not converge, or stops")
    out.append("        # with an error -- is recorded as failed and said, and the other")
    out.append("        # nodes and modes go on (engines/vibration-record.md § 4).")
    out.append("        # THE WALL IS NO NODE'S FAILURE: past it the wall's stop (a")
    out.append("        # RuntimeError, pyscf.md 3.9) is asked again here and raised,")
    out.append("        # the run ending failed, a launch running it again.")
    # WHETHER THE NODE FAILED is compared; WHY, in the deck's words
    # (:data:`_NODE_WHY`), is not -- a release that words it otherwise
    # changes no statement the same-calculation reading compares.
    out.append("        try:")
    out.append("            _mfj = _build_mf_at(_at, must_converge=False)")
    out.append("            _node_failed = not _mfj.converged")
    out.append(f"            {_NODE_WHY} = {_NODE_UNCONVERGED!r}")
    out.append("        except Exception as _exc:")
    out.append("            _mb_stop_if_past_wall(_MB_WALL_DEADLINE)")
    out.append("            _node_failed = True")
    out.append(f"            {_NODE_WHY} = ({_NODE_STOPPED!r}")
    out.append("                + f': {type(_exc).__name__}: {_exc}')")
    # A NODE as the probe's views name it (`vibration.node_words`).
    out.append("        if _node_failed:")
    out.append("            print(f'  WARN: mode {_idx_1}, {_mb_node_words(_j, len(_q))} '")
    out.append(f"                  f'(q = {{_q[_j]:+.4f}} {_Q_UNIT}): '")
    out.append(f"                  + {_NODE_WHY} + ' -- recorded as failed; the other '")
    out.append("                  'nodes and modes go on')")
    out.append("            _mos.append(None)")
    out.append("            _scf.append(None)")
    out.append("            _match.append(None)")
    out.append("            continue")
    # The window around each geometry's own HOMO -- the HOMO rule and the
    # window rule, molbuilder's, imported (spectra/pyscf_vibration).
    out.append("        _homo_j = _mb_homo_index(_mb_as_numpy(_mfj.mo_occ))")
    # THE EQUILIBRIUM WINDOW'S LENGTH AT EVERY NODE, by the window's one
    # rule (`spectra.pyscf_vibration.mo_window`, ``size``): a window cut
    # short at the basis's top padded, written null.
    out.append("        _win_j, _hiw_j = _mb_mo_window(_mb_as_numpy(_mfj.mo_energy),")
    out.append("                                       _homo_j, ES_N_HOMO_BELOW,")
    out.append("                                       ES_N_LUMO_ABOVE, size=_n_win)")
    out.append("        # EACH ORBITAL'S EQUILIBRIUM PARTNER, by the overlap of the two")
    out.append("        # geometries' orbitals (the `reordered` mark's rule).")
    out.append("        _S = gto.intor_cross('int1e_ovlp', mol, _mfj.mol)")
    out.append("        _match.append(_mb_orbital_match(_C_EQ, _mb_as_numpy(_mfj.mo_coeff),")
    out.append("                                        _S, _lo_eq, _homo_j - _hiw_j,")
    out.append("                                        _n_win))")
    out.append("        _mos.append(_win_j)")
    out.append("        _scf.append(float(_mfj.e_tot))")
    out.append("    modes_payload[_mode_pos]['electronic_structure'] = _mb_ModeElectronicStructure(")
    out.append("        state=_PROBE_STATE,")
    out.append("        mo_energies_eh=[None if _m is None else _mb_finite_or_none(_m)")
    out.append("                        for _m in _mos],")
    out.append("        scf_energies_eh=_scf,")
    out.append("        orbital_match=_match,")
    out.append("        homo_index_in_window=_homo_in_eq,")
    from .script_input import RUNTIME_NAME
    out.append(f"        scf_conv_tol={RUNTIME_NAME}['scf_conv_tol'],")
    out.append(f"        scf_conv_tol_grad={RUNTIME_NAME}['scf_conv_tol_grad'],")
    out.append("    ).to_dict()")
    out.append("    # Per-mode checkpoint -- live-watch can show ES")
    out.append("    # incrementally as each mode completes.")
    out.append("    state['modes'] = modes_payload")
    out.append("    _mb_write_spectra_payload(state, JSON_PATH)")
    out.append("    print(f'  Mode {_idx_1}: ES recorded')")
    out.append("")
    out.append("state['phase_es'] = PHASE_COMPLETE")
    out.append("_mb_write_spectra_payload(state, JSON_PATH)")
    out.append("print(f'Phase 4 done: {len(_selected)} modes with ES data')")
    out.append("")
    return out


# --------------------------------------------------------------------- #
# Final summary                                                         #
# --------------------------------------------------------------------- #


def _emit_final_summary() -> List[str]:
    out: List[str] = []
    out.append("# ============================================================")
    out.append("#  Done")
    out.append("# ============================================================")
    out.append("t1 = time.time()")
    out.append("print(f'" + SPECTRUM_END_MARKER + " {t1 - t0:.1f} s')")
    out.append("print(f'Results: {JSON_PATH}')")
    out.append("")
    return out


# The module's one public name: the deck composes the private
# emitters via explicit imports, and the Methods paragraph is what
# spectra/methods.py documents as this engine's fragment.
__all__ = ["pyscf_methods_fragment"]

# --------------------------------------------------------------------- #
# Methods paragraph (engine-specific fragment)                          #
# --------------------------------------------------------------------- #


def pyscf_methods_fragment(cfg: "VibrationConfigView") -> str:
    """Engine-specific paragraph for the Methods section.

    Names PySCF + the specific Hessian /
    polarizability-derivative APIs used, with citation keys that
    resolve against ``docs/science/references.bib`` and bubble up into
    the trailing bibliography of the full Methods text
    (:func:`spectra.methods.render_methods_md` composes it in).
    """
    # Method-class-specific Hessian module name -- the PySCF API splits
    # hessian.rks / rhf by the composed class's own name (layout.scf_class).
    # A vibration's reference is restricted -- restricted-open and
    # unrestricted are refused before a deck exists (ES4) -- so it is rks or
    # rhf.  Sun2020 + Sun2018 cite the package itself; the analytic Hessian
    # API is covered by both.
    hessian_module = f"pyscf.hessian.{cfg.scf_class.lower()}"

    parts = [
        "All electronic-structure calculations were performed "
        "with PySCF [Sun2020, Sun2018], a Python-based ab "
        "initio package."
    ]

    # Analytic over finite-difference is a load-bearing claim for the
    # Methods reader (no FD noise on frequencies).  THE WHOLE-BODY MOTIONS
    # PROJECTED OUT, AND HOW MANY, are the composer's count clause, said once
    # (`spectra.methods`, `engines/vibration.md` § 4.10): this function is
    # handed `cfg` alone, and the count is the geometry's answer.
    frozen = list(getattr(cfg, "frozen_indices", []) or [])
    if frozen:
        parts.append(
            f"Analytic second derivatives were computed via "
            f"`{hessian_module}` for the free atoms only (PySCF's "
            f"`atmlst`), the held atoms entering through the "
            f"self-consistent field -- partial Hessian vibrational "
            f"analysis [Head1997, LiJensen2002], with the block taken "
            f"from the full adsorbate-plus-environment energy [Besley2008] "
            f"as in Q-Chem's implementation [QChemPHVA]; the partial "
            f"Hessian was mass-weighted and diagonalized."
        )
    else:
        parts.append(
            f"The harmonic Hessian was obtained analytically via "
            f"`{hessian_module}`, mass-weighted and diagonalized."
        )
    # THE SOLVENT, where one was asked: every mean field of the run -- the
    # relaxation, the Hessian, each displaced point -- carries the same
    # continuum (`scf_setup.emit_solvent_apply_fn`), and the model is part
    # of what was computed.
    from .scf_setup import solvent_left_out, solvent_of
    solvent = solvent_of(cfg)
    if solvent:
        from .scf_setup import SOLVENTS
        # ...AND WHAT WAS COMPUTED WITHOUT ITS RESPONSE, said as the
        # settings gate says it (`scf_setup.solvent_left_out`): the text a
        # person copies into a paper never claims a term the run left out.
        left_out = [what for what, _off in solvent_left_out(cfg)]
        response = ("the Hessian including the solvent's own response"
                    if not left_out else
                    f"{' and '.join(left_out)} computed without the "
                    f"solvent's response to the atoms' motion")
        parts.append(
            f"The solvent, {solvent} (dielectric constant "
            f"{SOLVENTS[solvent]:g}), was modelled as a polarizable "
            f"continuum ({cfg.solvent_method}) at every self-consistent field "
            f"of the run, {response}, in the equilibrium-solvation "
            f"approximation [Tomasi2005, Cances1997]."
        )
    if frozen:
        # THE FROZEN SET, SAID OUT LOUD: freezing is the user's own
        # choice, and what it means must be explicit.  This paragraph is
        # what a reader of the results sees first, so the regime statement
        # lives here.
        # WHAT HELD THEM is the relaxation only when one ran: under
        # `already_relaxed` the deck relaxes nothing (`engines/vibration.md`
        # § 2.2), and the sentence must not claim a step that never happened.
        _held_by = ("the geometry relaxation constrained them (geomeTRIC "
                    "`$freeze`) and"
                    if not bool(getattr(cfg, "already_relaxed", False))
                    else f"no relaxation ran ({setting_label('already_relaxed')} "
                         "was on) and")
        # HOW MANY is the composer's count clause's; which, here.
        parts.append(
            f"The held atoms ({atom_words(sorted(frozen))}, counted "
            f"from 0) "
            f"were fixed throughout: {_held_by} no second "
            f"derivative was taken with respect to them, so the reported "
            f"frequencies are those of the free atoms moving in the "
            f"static field of the fixed ones.  Thermochemistry is "
            # WHY, in the one wording the result's thermochemistry note
            # says it in (:data:`_VIBRATIONAL_ONLY_HELD`).
            f"vibrational-only: {_VIBRATIONAL_ONLY_HELD}."
        )

    # Raman path: α is analytic (CPHF) at each displaced point; the
    # DERIVATIVE dα/dR is central finite differences over those
    # points [Komornicki1979]; the projection onto the normal coordinates
    # is cited as the infrared's is [Wilson1955] (`spectra.methods`).
    if cfg.compute_raman:
        parts.append(
            f"Polarizability derivatives dα/dR were computed by "
            f"central finite differences (±{_SWEEP_STEP_ANG:g} Å per "
            f"free Cartesian coordinate) of analytic CPHF "
            f"polarizabilities (`pyscf.prop.polarizability`) at "
            f"displaced geometries [Komornicki1979], then projected onto "
            f"the mass-weighted normal coordinates [Wilson1955] to obtain "
            f"Raman activities in Å⁴/amu."
        )

    # Density fitting note.  The emitted deck applies DF to the SCF
    # + Hessian path only; when Raman is computed the polarizability
    # points are forced NON-DF (pyscf-properties 0.1.x has no DF
    # polarizability -- see ``_emit_raman_block`` above), so the
    # Methods text must not claim DF across the board.  The Raman
    # caveat rides ONLY when compute_raman is on (mirrors the Raman
    # prose above) so a non-Raman run's Methods never mentions Raman.
    if cfg.density_fit:
        df_note = (
            "Density fitting (RIJK) was used for the SCF"
            + (" and analytic Hessian" if not frozen else
               "; the free-atom Hessian was evaluated without it, on a "
               "plain mean field at the same geometry, because PySCF's "
               "density-fitted Hessian takes no atom list")
            + (f"; the auxiliary basis was {cfg.auxbasis}."
               if getattr(cfg, "auxbasis", None) else
               f"; the auxiliary basis was selected automatically by "
               f"PySCF for the production {cfg.basis} basis.")
        )
        if cfg.compute_raman:
            df_note += (
                "  The polarizability evaluations that yield Raman "
                "activities are run without density fitting "
                "(pyscf-properties 0.1.x has no DF polarizability "
                "implementation)."
            )
        parts.append(df_note)

    # Grid level for DFT runs.
    if cfg.is_dft:
        parts.append(
            f"DFT integration used PySCF's grid level "
            f"{cfg.grid_level}."
        )

    return " ".join(parts)
