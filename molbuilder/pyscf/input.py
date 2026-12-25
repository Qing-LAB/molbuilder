"""molbuilder.pyscf.input -- generate a runnable PySCF script for
molecule relaxation / single-point work.

Its names:

    PySCFConfig      -- the parameters, imported from ``config/pyscf.py``
    spec_for         -- the deck's spec, which `prep` renders and writes

The generated script runs as `"$_mb_py" <script>.py` beside `mb_pyscf.pyz`, the
molbuilder code it imports (`engines/pyscf.md` § 3): build mole -> SCF ->
(optional) optimization -> save outputs.

Module name: this lives at ``molbuilder/pyscf/input.py`` so an
``import pyscf`` inside the generated user script is unambiguous (the
file name avoids any possibility that ``pyscf`` resolves to our local
module instead of the actual PySCF library).
"""

from __future__ import annotations

from typing import List, Optional

from ..config.pyscf import PySCFConfig
# § 4 rule 2's reading of `restart`, shared with SIESTA -- one
# field, one rule, one place that reads it.
from ..identity import continues
from ..runfiles import TASK_FILE, deck_role, stdout_roles as _stdout_roles
from ..structure import Structure, one_line

#: THE ROLES THIS SCRIPT WRITES, spelled once (`job-contracts.md` § 2.2a).
#:
#: These appear inside EMITTED CODE -- the generated script composes them at
#: run time from its own ``JOB`` literal -- so `compose` cannot build them
#: here: the label does not exist yet at emit time.  What the constants buy is
#: the other half of the rule.  The role vocabulary still has ONE home, so a
#: role cannot be respelled in the emitted lines while the header, the
#: warm-file declaration and the reader all say something else.
from ..runfiles import (PYSCF_CHK, PYSCF_OPTIMIZED,  # noqa: E402
                        ROLE_CONSTRAINTS, ROLE_GEOM_TRAJ, ROLE_INITIAL,
                        ROLE_MOLWATCH, ROLE_SPECTRA)
from ..runfiles import ROLE_PYSCF_LOG as ROLE_LOG  # noqa: E402

#: THE LINE THIS DECK PRINTS WHEN IT REACHES ITS OWN END -- declared in
#: `end_lines`, which the reader imports and which travels beside the job
#: (`model/parse.md` § 5.5).
from .end_lines import END_MARKER   # noqa: E402

#: THE ROLE A PySCF RUN'S STDOUT HAS.  Imported, not spelled: the wrapper
#: derives the same answer from the same catalogue row
#: (`runwrap._stdout_role_of`), and the banner this module prints is the one
#: place a PERSON is told the filename.
PYSCF_STDOUT_ROLE = _stdout_roles("pyscf")[0]

#: geomeTRIC does not take a filename -- it takes a PREFIX and appends this
#: for its trajectory (the catalogue's, `runfiles.GEOMETRIC_APPENDS`).
#: Naming the tail is what lets the prefix be DERIVED from the role rather
#: than assembled next to it.
from ..runfiles import GEOMETRIC_APPENDS  # noqa: E402


def run_file_expr(names, role: str) -> str:
    """THE PYTHON EXPRESSION A DECK NAMES ONE OF ITS RUN'S FILES WITH: its
    ``JOB`` and the tail the stage's names give the role
    (`runfiles.RunNames.tail`) -- a file of the run, named once in its
    run's folder (`project-layout.md` § 1.6.1) -- PySCF's own restart
    files too (``.chk``, ``_optimized.xyz``, rows of
    `runfiles.ENGINE_FILES`), which their rows name on the label alone, so
    they carry across rungs (`job-contracts.md` § 2.2a)."""
    return f"JOB + {names.tail(role)!r}"


def emit_continuation_read(names, labels) -> List[str]:
    """THE LINES A CONTINUING RUN STARTS FROM THE GEOMETRY ITS PREVIOUS START
    KEPT WITH -- the ``_optimized.xyz`` it left, when there is one -- into the
    deck's ``_atom_block``: ``labels`` are the deck's own, from prep, one per
    atom (`model/chemistry.md` § 3: where an engine is handed the label, it
    is the label -- an ECP is keyed by it), and the coordinates the kept
    file's, read by the codec (`StructureCodec.geometry_of`), paired one to
    one in the atoms' order, which PySCF keeps; a file of another atom count
    stops the run with that said."""
    return [
        f"_opt_path = _mb_outfile({run_file_expr(names, PYSCF_OPTIMIZED)})",
        "if _os.path.exists(_opt_path):",
        "    _mb_kept = _mb_StructureCodec.geometry_of(_opt_path)",
        f"    _atom_block = [(_mb_label, tuple(_mb_xyz)) for _mb_label, _mb_xyz"
        f" in zip({list(labels)!r}, _mb_kept.positions.tolist(), strict=True)]",
        '    print(f"[molbuilder] continuation: loaded geometry from '
        '{_opt_path} ({len(_atom_block)} atoms)")',
    ]


def geometric_prefix_expr(names) -> str:
    """The expression for geomeTRIC's PREFIX -- its trajectory's name, as
    the stage's names give it, less the tail geomeTRIC appends: the
    trajectory then lands under the run's own name."""
    tail = names.tail(ROLE_GEOM_TRAJ)[:-len(GEOMETRIC_APPENDS)]
    return f"JOB + {tail!r}"


# ONE name for each door this writer opens -- the deck's own names among
# them, spelled once in the same-calculation reading (`script_input`) --
# imported once at module scope, as `siesta/input.py` does.
from .. import script_emit as _sc
from .script_input import (PARAMS_NAME, RUNTIME_NAME, SIDECAR_NAME,
                           TARGETS_NAME, WORDS_NAME)
from ..envs.hints import fix_cmd as _fix_cmd, where_typed as _where_typed
from . import layout as _layout


def pyscf_repair_command() -> str:
    """The command that repairs the PySCF env, its optional packages too --
    the env's one repair (`envs.hints.repair_cmd`, the line `envs doctor`
    prints and its recipe's self-test names) by the env's one name
    (`diagnostics.DEFAULT_ENV_NAMES`), written into a PySCF script for each
    word it says about a package the env lacks: the optimization deck's stop
    at a missing geomeTRIC, the vibration script's at a missing
    polarizability (Raman) and its word at the analytic infrared's absence
    (`spectra.pyscf_vibration.dipole_derivatives`)."""
    from ..diagnostics import DEFAULT_ENV_NAMES
    from ..envs.hints import repair_cmd
    return repair_cmd(DEFAULT_ENV_NAMES["pyscf"]) + _where_typed()


#: How many times an open-shell SCF may be re-converged from the
#: orbitals ``mf.stability()`` suggests before the script gives up and
#: warns.  Three (user decision 2026-08-13): a genuine broken-symmetry
#: solution is usually repaired on the first restart, and a case that
#: survives three has a problem no amount of retrying will fix.
#: Exhausting them WARNS and continues -- a hint does not end the run.
_STABILITY_MAX_RESTARTS = 3

#: How much the energy must FALL for a stability restart to count as a
#: repair, in Hartree.  1e-8 Ha is far below chemical significance
#: (1 kcal/mol = 1.6e-3 Ha) and comfortably above SCF numerical noise.
#:
#: The energy is the criterion, not the orbital coefficients.  Comparing
#: coefficients looks obvious and is wrong: a degenerate shell -- O2's
#: pi pair, any symmetric radical -- can be rotated freely within its
#: degenerate space, so ``stability()`` returns numerically different
#: orbitals describing an identical state, for ever.  Measured on O2
#: triplet UHF/STO-3G: round 1 genuinely repairs (dE = -1.5e-03), then
#: rounds 2 and 3 return dE = +3.6e-10 and +1.6e-09 -- no improvement,
#: yet a coefficient test called all three unstable and the run ended
#: with a false warning.
_STABILITY_ENERGY_TOL = 1e-8


# --------------------------------------------------------------------- #
#  Solvent presets (dielectric constants at 25 deg C)                  #
# --------------------------------------------------------------------- #


# The PCM dielectric table lives in scf_setup.SOLVENTS (one home
# for both decks); this alias serves one reader -- the deck
# header's solvent line.
from .scf_setup import solvent_header_lines, solvent_of
from molbuilder.constants import HARTREE_EV as _HARTREE_EV
from molbuilder.constants import (
    HARTREE_BOHR_EV_ANGSTROM_ASE as _HARTREE_BOHR_EV_ANG_ASE)


# --------------------------------------------------------------------- #
#  Renderer                                                             #
# --------------------------------------------------------------------- #


def _atoms_block(struct: Structure, positions, indent: str = "    ") -> str:
    """Format atoms as PySCF's multi-line `atom=` string (Angstrom).

    ``positions`` are the engine's (`cell.to_engine`, § 6.0 of
    `model/structure-periodicity.md`), never the design coordinates: every
    engine is handed the same placement, and the deck records it."""
    lines = []
    for el, (x, y, z) in zip(struct.elements, positions):
        lines.append(f"{indent}{el:<2s}  {x:14.8f}  {y:14.8f}  {z:14.8f}")
    return "\n".join(lines)


#: THE OPTIMIZATION DECK'S NAME, as its spec records it (`DeckSpec.created_by`)
#: and its progress log's header names its writer (`engines/pyscf.md` § 4).
CREATED_BY = "molbuilder jobset prep"


def spec_for(struct: Structure,
                  config: PySCFConfig,
                  *,
                  names,
                  calculation: str) -> "_sc.DeckSpec":
    """Describe a Structure's PySCF deck -- the spec
    `script_emit.render_deck` renders into a runnable script.

    The result is what you'd write by hand if you knew exactly what
    every PySCF knob does -- its verbose comments let you read the file
    as documentation of the choices.

    ``names`` are the stage's (`runfiles.RunNames`): **which rung of the
    ladder this deck is**, and every name it chooses.  `engines/stages.md`
    § 1.1a: a PySCF ladder is one deck per stage (which stages share a job:
    `execution/job-request.md` § 3.3), and the stage's token is in every
    name the script itself chooses (consequence 1): PySCF's own log
    (``<JOB>_<NN>_<stage>.log``), geomeTRIC's trajectory
    (``<JOB>_<NN>_<stage>_geom_optim.xyz``) and the molwatch trajectory log
    (``<JOB>_<NN>_<stage>.molwatch.log``) -- the same three names SIESTA
    suffixes (:func:`run_file_expr`).

    **The ``JOB`` literal stays unsuffixed**, exactly as SIESTA's ``SystemLabel``
    does and for the same reason (§ 1.1a, consequence 2): the engine finds the
    previous rung's checkpoint and optimized geometry by that name, so a name
    that changed per rung would hide them.

    The deck's own filename carries the token too; the caller names it, not
    this function.
    """
    # THE ONE PLACEMENT, computed once: the atom literal writes these
    # positions and the deck's ENGINE-OFFSET record states the same frame.
    from ..cell import to_engine as _to_engine
    _frame = _to_engine(struct)
    is_dft = config.is_dft
    label = config.job_name
    v = config.verbose_comments

    if calculation == "vibration":
        # The kind is a RENDER ARGUMENT, like the stage token: the seam
        # stays ONE per engine, and the vibration deck is this engine
        # learning a second calculation (spectra-migration plan § 2).
        from .vibration_deck import vibration_spec
        return vibration_spec(struct, config, names=names)
    # WHICH KINDS PySCF RUNS is the kind table's (`kind(...).on`), which
    # refuses another naming the engines it runs on.
    from ..kind_table import kind as _kind
    _kind(calculation).on("pyscf")
    # WHAT THIS KIND HOLDS, its fact, handed by each block below to the
    # structure's one read of the atoms held (`Structure.held_atoms`).
    holds_for_spectrum = _kind(calculation).holds_for_spectrum
    # THE ELECTRONIC STATE, resolved once (`science/chemistry-correctness.md`
    # § 2a): the charge, the count and the SCF class all come from it, each
    # written with where it came from.  What PySCF cannot run -- a floating
    # moment, restricted with unpaired electrons, a treatment it does not
    # have -- is refused by the gate `render_deck` runs before any text.
    # NOT WHEN A LABEL NAMES NO ELEMENT: the state is an electron count, and
    # that label is the gate's to refuse by name.  The text below
    # is written only after the gate, so it never meets the None.
    from ..chemistry import every_label_resolves
    from ..electronic_state import electronic_state
    state = (electronic_state(struct, config, kind=calculation)
             if every_label_resolves(struct) else None)
    charge = state.net_charge.value if state is not None else None
    # The CLASS is composed when the text is written, inside the blocks --
    # never here: this runs before the settings gate, and a treatment PySCF
    # cannot run has no class to compose; it is the gate's to refuse by name.
    # The gate is NOT run here -- `render_deck` owns step 3.3.  PySCF's
    # subject is the structure as it arrived, which is the framework's
    # default, so this spec names no `validate_subject`.

    # WHAT THE PARAMETERS SUB-STEP WRITES is not collected here.  The
    # framework keeps it as it walks the layout (`RenderedDeck.emitted`), and
    # the CHECK gate reads the finished file back and asks whether each line
    # survived into it -- the rule that closes the loop between what this
    # deck intended and what PySCF will read (`script-preparation.md` § 4.3).
    # A list this writer kept would say what the writer believed.
    def _science_a(struct, config) -> str:
        """One run of the deck's science, in the order PySCF reads it.

        The layout is walked in order, so what sits between two runs of
        settings sits between them in the deck too.
        """
        out: List[str] = []
        held = struct.held_atoms(for_spectrum=holds_for_spectrum)
        method_class = _layout.scf_class(state)
        # ------------------------------------------------------------- header
        summary_line = (f"{struct.n_atoms} atoms, charge={charge:+d}, "
                        f"2S={state.unpaired_electrons.value}")
        out.append('"""PySCF input script generated by molbuilder.')
        out.append("")
        out.append(f"System    : {docstring_words(struct.title or 'untitled')}")
        out.append(f"Atoms     : {summary_line}")
        out.append(f"Method    : {method_class} / "
                   f"{config.functional if is_dft else 'HF'}")
        out.append(f"Basis     : {config.basis}")
        if config.optimize:
            # ONE rung's targets, because one deck IS one rung: a ladder is N
            # decks and N jobs (`stages.md` § 1.1a).  A summary of the whole
            # ladder would be this deck describing runs it cannot see.
            out.append(f"Optimizer : geomeTRIC   (stage {names.stage})")
            # THE STEP BOUND BY ITS KEYWORD, EACH GRADIENT TARGET IN ITS
            # UNIT, the catalogue's (`layout.keyword`, `layout.unit_of`,
            # `engines/pyscf.md` § 3).
            out.append(f"            {_layout.keyword('geom_max_steps')}="
                       f"{config.geom_max_steps}, "
                       f"grms={config.geom_grms:.1e} "
                       f"{_layout.unit_of('geom_grms')}, "
                       f"gmax={config.geom_gmax:.1e} "
                       f"{_layout.unit_of('geom_gmax')}, "
                       f"conv_tol={config.scf_conv_tol:.1e}")
        out += solvent_header_lines(config)
        out.append("")
        out += emit_run_with(names)
        out.append("")
        out += emit_outputs_block(
            names, log=config.log_file, chk=config.chkfile,
            initial=config.save_initial_xyz,
            optimized=config.save_optimized_xyz and config.optimize,
            trajectory=config.optimize and config.write_trajectory,
            progress_log=config.optimize and config.write_molwatch_log,
            held=config.optimize and bool(held))
        out.append("")
        out.append("Environment:")
        out.append("    The run script activates it; this is how it gets built.")
        out.append("    Bootstrap managed environments once:")
        out.append("        " + _fix_cmd("bootstrap", "--yes") + _where_typed())
        out.append("\n")
        out.append('"""')
        out.append("")

        # ---------------- The run's own set-up, from the bundle ------------
        # Its run settings first, in their block (`job-contracts.md` § 3.1),
        # then the deck's anchor and the bundle, its threads -- sized, and
        # BLAS capped, before numpy loads -- and what it records about
        # itself (`runtime_info`, `engines/pyscf.md` § 3), then its words,
        # before anything that says one (:func:`emit_words`).
        out += emit_run_settings_block(config)
        out += emit_script_head()
        out += emit_runtime_facts()
        out += emit_words(CREATED_BY)
        out.append("import time")
        # ``_os`` is used by the warm-restart blocks (geometry override
        # at gto.M() time + chkfile SCF init-guess after mf is built).
        # Hoisted out of the chkfile-conditional emission so the geometry
        # warm-restart, which runs unconditionally before mol is built,
        # can call ``_os.path.exists`` without depending on a downstream
        # conditional import landing in the script.
        out.append("import os as _os")
        out.append("")
        # Import only what the script actually uses.  Hartree-Fock (method
        # HF) never touches the dft module; DFT (the default) needs it.
        if is_dft:
            out.append("from pyscf import gto, scf, dft")
        else:
            out.append("from pyscf import gto, scf")
        # Size pyscf's thread pool AFTER import: env vars don't re-thread
        # an already-imported module (PySCF docs).
        out += emit_pyscf_threads()
        out.append("print(f'molbuilder: pyscf.lib.num_threads() "
                   f"= {{{RUNTIME_NAME}[\"n_threads_pyscf\"]}}')")
        out.append("")

        # THE GPU, when this run asks for it -- probed now, on the node that
        # runs it, and moved onto below once the mf is assembled (`to_gpu`).
        out += emit_gpu_probe()
        if config.optimize:
            # geomeTRIC is the one optimizer (`engines/pyscf.md` § 3).  Its
            # import is checked HERE, before any SCF is paid for, with a
            # one-line actionable message instead of a traceback; `relax`
            # imports the driver's `kernel` itself when it runs.
            out.append("try:")
            out.append("    from pyscf.geomopt import geometric_solver  # noqa: F401")
            out.append("except ImportError as _exc:")
            out.append("    raise SystemExit(")
            out.append('        "molbuilder PySCF script needs the geometric '
                       'optimizer package, which this env lacks.\\n"')
            out.append('        "Repair the env:\\n"')
            # THE ENV'S ONE REPAIR (:func:`pyscf_repair_command`), as a
            # PYTHON LITERAL, whatever the checkout's path holds
            # (`envs.hints.LAUNCHER` quotes it for a shell).
            out.append("        " + repr(pyscf_repair_command() + "\n"))
            out.append('        f"(import error: {_exc})"')
            out.append("    )")
        if solvent_of(config):
            out.append("from pyscf.solvent import pcm")
        out.append("")
        out.append("t0 = time.time()")
        out.append(f'JOB = "{label}"')
        out.append("")
        # Every molbuilder function the script runs, from the bundle its head
        # put on the path (`engines/pyscf.md` § 3): the structure codec -- the
        # pair writer, and the one text read a continuing run reads its last
        # geometry with -- the progress-log writer, the relaxation, and the
        # move onto the GPU -- all of them, whatever this deck's settings call.
        from ..atom_permutation import AtomIndexMap
        from ..runtime_info import to_gpu
        from ..trajectory_log.emitter import MolwatchEmitter
        from ..workingcopy_structure import StructureCodec
        from .relax_policy import past_wall, relax, wall_deadline
        out += emit_bundle_imports(StructureCodec, MolwatchEmitter, relax,
                                   wall_deadline, past_wall, to_gpu,
                                   AtomIndexMap)

        # ---- _save_structure helper (the PAIR writer), defined EARLY
        #      so the initial-geometry snapshot can be
        # captured *before* any optimization mutates `mol` ------------
        if config.save_initial_xyz or config.save_optimized_xyz:
            out += emit_sidecar_constant(sidecar_for(struct))
            out += emit_save_helper(v)

        # ------------------------------------------------------------- molecule
        if v:
            out.append("# ============================================================")
            out.append("#  Build the molecule")
            out.append("# ============================================================")
            # THE REASONS COME FROM THE CATALOGUE, even here.  These four are
            # ARGUMENTS of the ``gto.M(...)`` call rather than lines of their own,
            # so they are not walked by the parameters sub-step -- but a value is
            # still written together with the reason it holds
            # (`script-preparation.md` § 3.2, W2), and the reason is still read from
            # the declaration rather than typed beside it.
            for _item in ("unpaired_electrons", "net_charge", "symmetry",
                          "max_memory_mb"):
                out += _sc.parameter(_item, "pyscf").note()
            # ...and WHERE the charge and the count came from, beside them
            # (`science/chemistry-correctness.md` § 2a, ES2).
            out.append(f"# charge = {charge:+d} ({state.net_charge.said}).")
            out.append(f"# spin (2S) = {state.unpaired_electrons.value} "
                       f"({state.unpaired_electrons.said}).")
        # Effective Core Potential.  Why one is worth declaring: for an
        # element like Pt (78 electrons) an ECP replaces the inner 60 with a
        # pseudopotential -- a large speedup, and more importantly a
        # correctness matter, since DFT without scalar-relativistic ECPs
        # gets Pt-Pt bond lengths and Au gaps wrong by ~0.1 A / ~1 eV.
        #
        # WHICH atoms is the user's declaration (``ecp`` + ``ecp_atoms``),
        # not a rule this generator applies.  The deck states what was
        # asked for; ``validation`` is where a structure that looks like it
        # wants an ECP gets said out loud, for a person to confirm.
        from .ecp import resolve_ecp
        ecp_chosen = resolve_ecp(struct, config.ecp, config.ecp_atoms)
        if ecp_chosen and v:
            _named = ", ".join(sorted(ecp_chosen))
            out += [
                f"# ECP `{config.ecp}` applied to: {_named}",
                f"# (from ecp_atoms = {list(config.ecp_atoms)!r}).  Empty either",
                "# side = no ECP; nothing is added that you did not name.",
            ]
        # Geometry warm-restart hook.  The atom literal is bound to
        # ``_atom_block`` so the if-exists block below can override it from
        # a prior run's ``<JOB>_optimized.xyz`` (analog to SIESTA's ``.XV``
        # read -- the per-engine warm-file inventory,
        # `execution/job-contracts.md` § 4.2).
        #
        # THE KEPT GEOMETRY'S COORDINATES, THIS DECK'S LABELS
        # (`emit_continuation_read`; `engines/pyscf.md` § 3): the file is the
        # previous run's own pair, written atomically by the codec, so a file
        # that cannot be read is not one molbuilder wrote, and the run stops
        # with the reader's words.
        out.append("_atom_block = '''")
        out.append(_atoms_block(struct, _frame.positions))
        out.append("'''")
        # THE READ IS GATED ON ``restart``, and on nothing else (`run-identity.md`
        # § 4 rule 2).  The geometry this reads is the PREVIOUS rung's, so no flag
        # of this deck's own -- not ``save_optimized_xyz``, which says whether this
        # run WRITES one, and not ``optimize``, which says whether this run relaxes
        # -- can answer whether to start from it.
        if continues(config):
            out += emit_continuation_read(names, struct.elements)
        out.append("mol = gto.M(")
        out.append("    atom       = _atom_block,")
        out.append(f'    basis      = "{config.basis}",')
        if ecp_chosen:
            # ONE shape: ``ecp.resolve_ecp`` returns ``{element: name}`` or
            # None, so this is a Python dict-literal every time.  It must NOT
            # be quoted -- a string-with-braces is what PySCF rejects as an
            # unknown ECP name.
            out.append(f'    ecp        = {ecp_chosen!r},')
        out.append(f"    charge     = {charge},")
        out.append(f"    spin       = {state.unpaired_electrons.value},")
        out.append(f"    symmetry   = {config.symmetry},")
        out.append(f"    verbose    = {config.verbose},")
        if config.log_file:
            # The token reaches the engine's log, exactly as it reaches
            # SIESTA's ``.out`` (`stages.md` § 1.1a, consequence 1).  ``JOB``
            # itself stays unsuffixed (consequence 2) -- what the engine finds
            # the previous rung's state by must not move.
            # THE TAIL, CUT FROM THE GRAMMAR (`runfiles.tail`): the script
            # supplies its own `JOB` at run time, so only what follows the
            # label can be emitted here -- and it is the end of the name
            # `compose` would build, not a second assembly of it.
            out.append(f'    output     = _mb_outfile('
                       f'{run_file_expr(names, ROLE_LOG)}),')
        # THE ZONE'S CAP (`job-contracts.md` § 3.1) -- `None` where none is
        # stated, which PySCF's `Mole.build` reads as not given, keeping its
        # own setting (`PYSCF_MAX_MEMORY`, else 4000 MB).
        out.append("    max_memory = MAX_MEMORY_MB,   # MB, the run settings'")
        out.append("    unit       = 'Ang',")
        out.append(")")
        out.append('print(f"Built mol: {mol.natm} atoms, {mol.nelectron} electrons, '
                   f'charge={charge:+d}")')
        # Capture the user's actual input geometry NOW, before the
        # relaxation moves it.
        if config.save_initial_xyz:
            if v:
                out.append("# Snapshot the input geometry before any optimization runs.")
            out.append(emit_save_call("mol", ROLE_INITIAL, names))
        out.append("")

        # NOTE: the molwatch emitter is NOT constructed here.  It writes its
        # whole header -- including every ``# runtime.<key>`` line -- inside
        # __init__, so it must be built only once _RUNTIME_INFO is complete;
        # see the construction site below the SCF setup for the full story.

        # ------------------------------------------------------------- main scf
        out.append("# ============================================================")
        out.append("#  SCF setup")
        out.append("# ============================================================")
        if v:
            for _item in ("method", "spin_treatment"):
                out += _sc.parameter(_item, "pyscf").note()
            out.append(f"# The class is {state.method.value} with "
                       f"{state.spin_treatment.value} "
                       f"({state.spin_treatment.said}) -- written explicitly,")
            out.append("# never left for PySCF to re-rule.")
        out.append(f"mf = {_layout.scf_module(state)}.{method_class}(mol)")
        return "\n".join(out) if out else None

    def _science_b(struct, config) -> str:
        """One run of the deck's science, in the order PySCF reads it.

        The layout is walked in order, so what sits between two runs of
        settings sits between them in the deck too.
        """
        # ONE spelling for both decks (scf_setup.emit_solvent_lines): the
        # PCM decoration, or the gas phase said where it would be.  The
        # mf.PCM() form -- not pcm.PCM(mf) -- is load-bearing: only the
        # decorated-SCF form exposes .with_solvent.
        from .scf_setup import emit_solvent_lines
        out: List[str] = list(emit_solvent_lines(config))
        out.append("")
        return "\n".join(out) if out else None

    def _science_c(struct, config) -> str:
        """One run of the deck's science, in the order PySCF reads it.

        The layout is walked in order, so what sits between two runs of
        settings sits between them in the deck too.
        """
        out: List[str] = []
        held = struct.held_atoms(for_spectrum=holds_for_spectrum)
        if not config.level_shift:
            out += _layout.hard_scf_hint(state)
        if config.chkfile:
            out.append(f'{_layout.keyword("chkfile")} = _mb_outfile('
                       f'{run_file_expr(names, PYSCF_CHK)})')
            # Continuation: a rung that says ``continue`` starts its SCF from the
            # density the rung before it converged, instead of MINAO / atom.  That
            # turns "full SCF from scratch" into "small refine on top of a
            # converged DM", and it is the density half of what a rung hands the
            # next one -- the geometry half is the ``_optimized.xyz`` read above
            # (`stages.md` § 1.1a; SIESTA carries the same pair as .DM and .XV).
            #
            # Nested inside ``config.chkfile`` because PySCF reads the checkpoint
            # THROUGH ``mf.chkfile``: ``init_guess = "chkfile"`` with no path set
            # has nothing to open.  That is an engine coupling, not the write flag
            # doubling as a read gate -- ``restart`` is what decides, and this only
            # says the mechanism has to be wired up for it to be able to.
            #
            # Gated at runtime on a non-empty file as well, so a stale 0-byte
            # checkpoint from a crashed run does not trigger.  ``_os`` is imported
            # at the top of the script.
            if continues(config):
                out.append(f'_chk_path = _mb_outfile('
                           f'{run_file_expr(names, PYSCF_CHK)})')
                out.append("if _os.path.exists(_chk_path) and "
                           "_os.path.getsize(_chk_path) > 0:")
                out.append(f'    {_layout.keyword("scf_init_guess")} = "chkfile"')
                out.append('    print(f"[molbuilder] continuation: loading '
                           'SCF init guess from {_chk_path}")')

        # GPU patch: promote the fully-assembled production mf to its
        # gpu4pyscf equivalent when the probe at the script's start found
        # the GPU (`runtime_info.to_gpu`; nothing on a CPU run).  AFTER
        # density_fit / disp / PCM / chkfile / conv_tol, so the copy on the
        # device has every setting the CPU mf has.
        out.append("mf = _mb_to_gpu(mf) if _USING_GPU else mf")

        # Second-order (Newton-Raphson) SCF -- the last rung of the
        # convergence escalation, after DIIS and level shift / damping.
        #
        # Emitted AFTER the GPU promotion on purpose.  ``.to_gpu()`` wants
        # the fully-assembled plain SCF object (see the comment above), and
        # gpu4pyscf's own SCF classes carry ``.newton()`` (checked against
        # gpu4pyscf 1.7.0), so wrapping last works on both paths and
        # wrapping first would hand ``to_gpu`` a class it need not know.
        if config.scf_soscf:
            if v:
                out.append("")
                out.append("# Second-order SCF: solve for the orbital rotation "
                           "directly (Newton-Raphson)")
                out.append("# instead of extrapolating Fock matrices.  Costs "
                           "more per iteration and more")
                out.append("# memory, but converges cases where DIIS oscillates "
                           "indefinitely -- open-shell")
                out.append("# metals and near-degenerate frontier orbitals are "
                           "the usual reasons.")
                out.append("#")
                out.append("# Two behaviours change and neither is an error:")
                out.append(f"#   * {_layout.keyword('scf_max_cycle')} now "
                           f"counts MACRO iterations (each runs many micro-")
                out.append("#     iterations), so the same number buys far more "
                           "work than under DIIS.")
                out.append(f"#   * {_layout.keyword('diis_space')} / "
                           f"{_layout.keyword('damp')} stop applying -- the "
                           f"Newton solver does not")
                out.append("#     use them.  Its own damping knob is "
                           "mf.ah_level_shift (default 0).")
            _newton = _layout.keyword("scf_soscf")
            out.append(f"mf = {_newton}()")
            out.append(f'print("[molbuilder] SCF solver: second-order (SOSCF, '
                       f'{_newton}()); {_layout.keyword("scf_max_cycle")} '
                       f'counts macro iterations.")')

        # Record what the SCF will ACTUALLY converge to, read off the LIVE
        # object rather than restated from the config -- a reported value
        # that cannot drift from what the run did.  conv_tol_grad stays
        # None until kernel() derives it, so apply PySCF's own rule here
        # (scf.hf.kernel: sqrt(conv_tol)) to report a number rather than a
        # null.  Which of the two it is gets recorded alongside, because
        # "we chose 3.2e-5" and "PySCF derived 3.2e-5" are different facts.
        out.append("")
        out += emit_scf_criteria_readback("mf")
        out.append(f"{RUNTIME_NAME}['scf_soscf'] = {bool(config.scf_soscf)!r}")
        out.append(f"{RUNTIME_NAME}['scf_solver_class'] = type(mf).__name__")
        out.append("print(f\"[molbuilder] SCF convergence: energy "
                   f"{{{RUNTIME_NAME}['scf_conv_tol']:.1e}} Hartree, orbital "
                   f"gradient {{{RUNTIME_NAME}['scf_conv_tol_grad']:.1e}} \"\n"
                   f"      f\"({{{RUNTIME_NAME}['scf_conv_tol_grad_source']}}); "
                   f"solver {{{RUNTIME_NAME}['scf_solver_class']}}.\")")

        out += emit_effective_parameters(config,
                                          calculation=calculation,
                                          state=state)
        out += _emit_runtime_from_parameters()

        # Construct the molwatch emitter HERE -- after the SCF setup, after
        # the _RUNTIME_INFO writes above -- and then wire the callback.
        # MolwatchEmitter.__init__ writes the ENTIRE header, every
        # ``# runtime.<key>`` line included, and a log header cannot be
        # rewritten once the first data block follows it.
        #
        # So the rule is: _RUNTIME_INFO is populated FIRST, the emitter is
        # built AFTER.  Any future runtime fact belongs above this line.
        if config.optimize and config.write_molwatch_log:
            out += emit_molwatch_emitter(
                v, config, names,
                frozen_atoms=held)
            out.append(_emit_molwatch_callback_wire("mf"))
        out.append("")

        # ---------------------------------------------- SCF + stability
        # BEFORE any geometry work.  Optimizing on a broken-symmetry saddle
        # produces a wrong geometry and wrong frequencies, and finding out
        # afterwards helps nobody.  Open-shell only; a closed-shell check is
        # a singlet->triplet question the user rarely asked.
        _stability_checked = state.spin_treatment.value == "unrestricted"
        _derived["stability_checked"] = _stability_checked
        if _stability_checked:
            out += _emit_stability_block(config, v)

        # ------------------------------------------------------------- run
        if config.optimize:
            if v:
                out.append("# ============================================================")
                out.append("#  Geometry optimization")
                out.append("# ============================================================")
                out.append("# geomeTRIC is the one optimizer (translation-rotation-")
                out.append("# invariant internal coords, robust on large steps).")
                out.append(f"# This deck is one stage of the ladder in "
                           f"{TASK_FILE}; its")
                out.append("# targets are the stage's, below.  docs/engines/tuning.md")
                out.append("# sect. 2.4 has the shipped stages and their citations.")
            # Frozen-atom constraints (three-stage contract carrier).  When
            # the structure holds atoms for this kind (its one read,
            # `Structure.held_atoms`, told the kind's fact), write a sibling
            # <JOB>.constraints.txt at run time and pass it to geomeTRIC via
            # the ``constraints=`` kwarg.  Its atoms are geomeTRIC's numbers,
            # from 1 (`engine_atom_index.geometric_numbering`).
            # See molbuilder/structure.py + pyscf/vibration_emitters.py for the
            # cross-engine carrier.
            frozen = held
            emit_constraints = bool(frozen)
            _derived["emit_constraints"] = emit_constraints
            if emit_constraints:
                if v:
                    out += [
                        '# The structure\'s held atoms '
                        '(Structure.held_atoms): hold these atom positions',
                        '# fixed during the optimisation.  The file numbers '
                        'them as geomeTRIC does, from 1;',
                        '# the atom indices here count from 0.  Without this '
                        'block geomeTRIC moves every atom.',
                    ]
                out += emit_constraints_file(frozen, names)
        return "\n".join(out) if out else None

    def _science_d(struct, config) -> Optional[str]:
        """The run itself: the optimiser call, or the single point.

        A block of its own so the six convergence targets are a SECTION of
        the layout rather than a section rendered inside a block
        (`script-preparation.md` § 4.2, *The membership rule*).
        """
        out: List[str] = []
        if config.optimize:
            out += _emit_optimization(
                config, _derived["emit_constraints"], names)
        else:
            if v:
                out.append("# ============================================================")
                out.append("#  Single-point SCF (no optimization)")
                out.append("# ============================================================")
            if not _derived["stability_checked"]:
                out.append("e = mf.kernel()")
            else:
                # Already converged AND stability-checked above; re-running
                # would repeat the work and discard the stabilised orbitals.
                out.append("# SCF converged + stability-checked above.")
            out.append('print(f"Total energy: {e:.8f} Hartree")')
            out.append("mol_eq = mol")
        out.append("")

        # ------------------------------------------------------------- save
        # _save_structure is defined early in the script (before mol is built),
        # and _initial.xyz was captured immediately after gto.M().  Here
        # we only write the FINAL geometry.
        if config.save_optimized_xyz and config.optimize:
            out.append("")
            out.append(emit_title_by_verdict("_GEOM_CONVERGED"))
            out.append(emit_save_call("mol_eq", PYSCF_OPTIMIZED, names))
        out.append("")
        out.append('print(f"\\n' + END_MARKER + ' {time.time() - t0:.1f} s")')

        # Post-processing hook.  Commented call templates for
        # the follow-ups users typically want after a relaxation.
        # Default-disabled so the script's behaviour is unchanged;
        # uncomment to enable.
        out.append("")
        out.append("# === Post-processing hook (commented templates) ===")
        if v:
            out += [
                "# Common follow-ups on the converged density at mol_eq.",
                "# All four use the already-built mf object; no extra SCF",
                "# (PySCF re-uses the converged density matrix) -- the cost",
                "# is one matrix multiply per analysis.  Enable any subset.",
            ]
        out += [
            "#",
            "# 1. Mulliken population (per-atom partial charges):",
            "# pop, chg = mf.mulliken_pop()",
            "# print('Mulliken charges:', chg)",
            "#",
            "# 2. Dipole moment (Debye):",
            "# dip = mf.dip_moment(unit='Debye')",
            "# print(f'Dipole moment: {dip}')",
            "#",
            "# 3. Full SCF analyze() report (energies, gaps, populations):",
            "# mf.analyze()",
            "#",
            "# 4. NPA / NBO charges (cleaner than Mulliken; needs nbo wrap):",
            "# from pyscf import lo",
            "# c_nao = lo.orth.lowdin(mol_eq.intor('int1e_ovlp'))",
            "# # ... see PySCF docs for full NPA / NBO recipe",
        ]

        # ------------------------------------------------------------- hints
        if v:
            out += _emit_troubleshooting_block(config, state=state)

        return "\n".join(out) if out else None


    # WHAT THIS DECK DERIVED -- the one channel between layout members, and
    # the same one `siesta/input.py` keeps.  A block that closes over its own
    # locals cannot be split, and splitting is what puts a section where the
    # framework can see it; `emit_constraints` and `stability_checked` are
    # worked out while one block renders and read by the next.
    _derived: dict = {}

    # ----- ONE DeckSpec, and the framework runs the step -----
    # The reader's section, the record blocks and the banner are the
    # framework's (`script-preparation.md` § 4.2a).
    spec = _sc.DeckSpec(
        engine="pyscf", calculation=calculation,
        engine_frame=_frame,
        layout=(_sc.Block("system, molecule and the mean field", _science_a),
                # THE FUNCTIONAL, THE GRID, DENSITY FITTING AND DISPERSION, and
                # below THE SCF SETTINGS, go through the one door
                # (`execution/script-preparation.md` § 4.2): the section names
                # the catalogue items and ``layout.line`` says how PySCF spells
                # each one; the framework writes the catalogue's note above the
                # value, and skips whatever ``line`` declines.
                _layout.THEORY_SECTION,
                _sc.Block("solvent and the SCF preamble", _science_b),
                _layout.SCF_SECTION,
                _sc.Block("what the run writes", _science_c),
                *((_layout.GEOMETRY_SECTION,) if config.optimize else ()),
                _sc.Block("the run itself", _science_d)),
        line=_layout.line(config, is_dft=is_dft),
        # W10's context, DECLARED.  The SAME dict the blocks above write into
        # as they render -- passed by reference, so what the log prints after
        # the walk is what the blocks actually agreed on, not a copy taken
        # before they ran.
        derived=_derived,
        # section_title: the framework's default.  It stays a slot because
        # the comment character is genuinely an engine's syntax; it is
        # simply not one these two differ on.
        created_by=CREATED_BY,
        check_rules=_layout.check_rules,
    )
    return spec


def emit_effective_parameters(cfg: PySCFConfig,
                               calculation: Optional[str] = None, *,
                               state) -> List[str]:
    """Record, at run time, **every** parameter this run is set to.

    Three columns, because three different questions get asked when a result
    looks wrong:

    * **catalogue** -- what this project recommends. Tells you whether a value
      was a deliberate choice or just what you got.
    * **this run** -- what the description resolved to. The request.
    * **engine** -- what ``mol`` / ``mf`` actually hold, read off the live
      objects after setup and before any work starts.

    **The third column is why this exists.** A value that silently failed to
    apply -- a solver that overrode it, a wrapper that changed what it counts --
    shows up as a *disagreement between columns two and three*. A record that
    only echoed our own intent could never show that.  ``None`` means we did not
    ask -- the engine has no such setting: a molbuilder-level flag like
    ``save_optimized_xyz`` still decides what the run produces, so it is
    recorded, but there is nothing to read it back from.  ``(absent)`` means we
    asked and the object did not have it, which is itself worth seeing.

    **The rows are `script_emit`'s** (``parameter_row``, § 5d.3a of
    `model/parse.md`): one JSON array each, the format SIESTA's wrapper writes
    and ``deck_record.read_parameters_fence`` reads.  ``calculation`` narrows
    the items to the kind this deck runs.

    **The electronic state's four items record what was RESOLVED** (``state``,
    `science/chemistry-correctness.md` § 2a): a blank charge or spin is the
    instruction "work it out", and the request this run made is the answer,
    not the blank -- the third column then shows whether PySCF holds it.

    **Full coverage, and generated.**  Every catalogue item this engine
    declares appears -- values a person changed, values left at the default,
    and values that never reach the engine.  The list comes from the catalogue
    and the read-back path from each item's own ``anchor``, so a new parameter
    joins the record with no edit here.  A hand-kept list would answer *what
    somebody remembered to add*.
    """

    v = cfg.verbose_comments
    out: List[str] = [""]
    if v:
        out.append("# Every parameter this run is set to, recorded before any")
        out.append("# work starts.  The last column is read off the live PySCF")
        out.append("# objects: if it disagrees with the one before it, the")
        out.append("# setting did not take.")
    out.append("def _mb_read(_fn):")
    out.append("    try:")
    out.append("        return _fn()")
    out.append("    except Exception:")
    out.append("        return '(absent)'")
    out.append("")
    out.append(f"{PARAMS_NAME} = {{}}")
    block = run_settings_block_names()
    # THE STATE ITEMS, as the one electronic state resolved them -- every
    # item `template.STATE_ITEMS` names.
    from ..template import STATE_ITEMS, default_of, inactive_settings
    _resolved = {name: getattr(state, name).value for name in STATE_ITEMS}
    # WHAT ENTERS NOTHING HERE has no object to read back: a setting whose
    # `active_when` the others do not meet (`template.inactive_why`) -- a
    # solvent model with no solvent, the gas phase.
    _off = inactive_settings(cfg, engine="pyscf", calculation=calculation)
    for name in _layout.recorded_items(calculation):
        param = (_sc.parameter(name, "pyscf", value=_resolved[name])
                 if name in _resolved
                 else _sc.parameter(name, "pyscf", config=cfg))
        expr = _layout.readback(param)
        # `functional` and `grid_level` wait on DFT (`active_when`): no such
        # attribute on a Hartree-Fock object.  `mf.disp` is one
        # (`scf.hf.SCF.disp`), and HF takes the correction, so it is read back
        # like any other setting (pyscf.md § 7a).
        if name in _off:
            expr = None
        third = f"_mb_read(lambda: {expr})" if expr else "None"
        # A RUN SETTING'S ROW READS ITS ZONE, by name (`job-contracts.md`
        # § 3.1): the one line that states it.
        said = (block[name] if name in block
                else repr(_layout.as_written(name, param.value)))
        # The catalogue's default FOR THIS CALCULATION, the one default
        # (`template.default_of`).
        out.append(f"{PARAMS_NAME}[{name!r}] = "
                   f"({default_of(param.declaration, calculation)!r}, "
                   f"{said}, {third})")
    out.append("")
    out.append("import json as _mb_json")
    from ..deck_record import (BLOCK_PARAMETERS, PARAMETER_ROW_PREFIX,
                               begin_marker, end_marker)
    out.append('print("' + begin_marker(BLOCK_PARAMETERS) + '")')
    out.append(f"print({_sc.PARAMETER_COLUMNS_LINE!r})")
    out.append(f"for _k, (_d, _r, _e) in {PARAMS_NAME}.items():")
    out.append(f"    print({PARAMETER_ROW_PREFIX!r} + _mb_json.dumps("
               f"[_k, _d, _r, _e], default=repr))")
    out.append('print("' + end_marker(BLOCK_PARAMETERS) + '")')
    return out


def emit_scf_criteria_readback(mf: str) -> List[str]:
    """Lines recording what the SCF will ACTUALLY converge to, read off the
    solver ``mf`` names rather than restated from the config -- a reported
    value that cannot drift from what the run did.  ``conv_tol_grad`` stays
    ``None`` until ``kernel()`` derives it, so PySCF's own rule is applied
    here (``scf.hf.kernel``: sqrt(conv_tol)) and which of the two it is gets
    recorded alongside: *we chose 3.2e-5* and *PySCF derived 3.2e-5* are
    different facts.  Both decks call it, so the progress log states the
    same criteria for either (`molwatch_grammar.scf_criteria`)."""
    tol = _layout.keyword_on("scf_conv_tol", mf)
    grad = _layout.keyword_on("scf_conv_tol_grad", mf)
    return [
        f"{RUNTIME_NAME}['scf_conv_tol'] = float({tol})",
        f"{RUNTIME_NAME}['scf_conv_tol_grad'] = float({grad} "
        f"if {grad} is not None else {tol} ** 0.5)",
        f"{RUNTIME_NAME}['scf_conv_tol_grad_source'] = ('explicit' "
        f"if {grad} is not None else 'derived: sqrt(conv_tol)')",
    ]


def _emit_runtime_from_parameters() -> List[str]:
    """The optimization deck's runtime header from the record above -- the
    effective value where there is one, the request otherwise.  Apart from
    the record so a deck can print the record without it: the vibration
    deck's `_RUNTIME_INFO` rides into its spectrum file, which must not become
    a second home for every parameter.

    **It fills; it never overwrites** what the deck already read off the
    solver.  PySCF leaves ``conv_tol_grad`` unset until ``kernel()``, so the
    record reads it back as nothing and falls back to the request -- 0, the
    configuration's "let PySCF derive it" -- while the deck had read back the
    value PySCF will use, sqrt(conv_tol)."""
    return ["# the effective value where there is one, the request otherwise;",
            "# what the deck read off the solver above stands",
            f"{RUNTIME_NAME}.update({{_k: (_r if _e is None else _e)",
            f"                      for _k, (_d, _r, _e) in {PARAMS_NAME}.items()",
            f"                      if _k not in {RUNTIME_NAME}}})"]


def _emit_stability_block(cfg: PySCFConfig, v: bool) -> List[str]:
    """Initial SCF + open-shell stability loop, emitted BEFORE any
    geometry work.

    Why before.  An open-shell SCF can converge to a broken-symmetry
    SADDLE point: the energy stops changing, ``mf.converged`` is True,
    and the wavefunction is still not the variational minimum.

    What it does: converge, check, and if the check hands back
    better orbitals, rebuild the density matrix from them and converge
    again -- up to three times.  Persistent instability WARNS and
    continues (user decision 2026-08-13): a hint does not get to end the
    run.

    Measured on O2 triplet UHF/STO-3G, which is internally unstable:
    the first SCF reports -147.63404851 Ha as converged; one restart
    from the suggested orbitals gives -147.63555611 Ha, 1.5 mHa lower,
    and the next check then passes.

    Emitted only for UKS / UHF.  Closed-shell stability is a
    singlet->triplet question that is rarely the user's concern and
    costs a check nobody asked for.
    """
    out: List[str] = []
    if v:
        out += [
            "# ============================================================",
            "#  SCF + open-shell stability check",
            "# ============================================================",
            "# An open-shell SCF can settle on a broken-symmetry SADDLE",
            "# point: the energy stops moving and `mf.converged` is True,",
            "# but the wavefunction is NOT the lowest-energy one.  Every",
            "# geometry step and every frequency computed afterwards would",
            "# then describe the wrong electronic state.",
            "#",
            "# So we converge, ask `mf.stability()`, and if it hands back",
            "# better orbitals we rebuild the density matrix from them and",
            "# converge again -- before any geometry work starts.",
            "#",
            "# On O2 triplet (UHF/STO-3G) the first SCF reports",
            "# -147.63404851 Ha as converged; one restart gives",
            "# -147.63555611 Ha -- 1.5 mHa lower -- and is then stable.",
            "#",
            "# A run that is still unstable after the retries WARNS and",
            "# continues: this is advice, not a veto.  The log says which",
            "# of the three outcomes happened, so 'checked and stable' is",
            "# never confused with 'never checked'.",
        ]
    out += [
        'print("\\n=== Stage: SCF + stability ===")',
        "e = mf.kernel()",
        'print(f"[molbuilder] initial SCF: {e:.8f} Hartree '
        '(converged={mf.converged})")',
        "",
        f"_MB_STABILITY_MAX = {int(_STABILITY_MAX_RESTARTS)}",
        f"_MB_STABILITY_ETOL = {_STABILITY_ENERGY_TOL!r}",
        "_MB_STABILITY_ROUNDS = 0",
        "_MB_STABLE = None          # None = could not check",
        "import numpy as _mb_np",
        # ASKED, NEVER CALLED (`engines/pyscf.md` § 7.3): gpu4pyscf's GPU
        # classes DECLARE they have no stability analysis -- `stability =
        # NotImplemented` -- and calling that raises a TypeError.  The
        # engine's own declaration
        # is read instead, and a check that cannot run says so below.
        "_mb_stability = getattr(mf, 'stability', None)",
        "",
        "def _mb_host(_a):",
        "    # a GPU array onto the host, for the comparison below",
        "    return _mb_np.asarray(_a.get() if hasattr(_a, 'get') else _a)",
        "",
        "if not callable(_mb_stability):",
        '    print("[molbuilder] stability: NOT CHECKED -- this mean field '
        'declares no stability analysis (on the GPU, gpu4pyscf does not '
        'implement it)")',
        "else:",
        "    try:",
        "        for _r in range(1, _MB_STABILITY_MAX + 1):",
        "            _internal = _mb_stability()[0]",
        "            if _mb_np.allclose(_mb_host(_internal),",
        "                               _mb_host(mf.mo_coeff)):",
        "                _MB_STABLE = True      # nothing suggested at all",
        "                break",
        "            _e_prev = e",
        "            e = mf.kernel(mf.make_rdm1(_internal, mf.mo_occ))",
        "            if e < _e_prev - _MB_STABILITY_ETOL:",
        "                _MB_STABILITY_ROUNDS = _r",
        '                print(f"[molbuilder] stability round {_r}: '
        'instability repaired, "',
        '                      f"{_e_prev:.8f} -> {e:.8f} Hartree '
        '(dE={e - _e_prev:+.3e})")',
        "                continue",
        # The energy did not fall, so the orbitals stability() handed
        # back are not a better solution -- they are the SAME solution
        # expressed differently.  Degenerate shells (O2's pi pair, any
        # symmetric radical) are rotated freely within the degenerate
        # space, so a coefficient comparison flags them forever while
        # the physics is identical.  The energy is the criterion; the
        # coefficients are not.
        "            _MB_STABLE = True",
        '            print(f"[molbuilder] stability round {_r}: suggested '
        'orbitals gave no "',
        '                  f"further improvement (dE={e - _e_prev:+.3e}); '
        'treating as stable. "',
        '                  f"Common for degenerate shells, which are rotated '
        'freely within "',
        '                  f"the degenerate space.")',
        "            break",
        # THE LOOP RAN OUT, every restart lowering the energy: the state
        # the last one reached is asked no more (the energy is the
        # criterion, and asking it is one more restart), so the warning
        # below says what was tested -- never "still unstable" of a state
        # no check has seen (F12's reviews, D12).
        "        else:",
        "            _MB_STABLE = False",
        "    except NotImplementedError as _exc:",
        # Law A: a check that could not run says so.  Silence would read
        # as a clean bill of health.  A method that HAS the call and
        # refuses at run time answers this way; one that declares none
        # was asked above and never called.
        '        print(f"[molbuilder] stability: NOT CHECKED -- this method '
        'does not implement it ({_exc})")',
        "",
        "# One line, three distinguishable outcomes.",
        "if _MB_STABLE is None:",
        '    print("[molbuilder] stability: NOT CHECKED. The energy below '
        'has not been tested for a broken-symmetry solution.")',
        "elif _MB_STABLE and _MB_STABILITY_ROUNDS == 0:",
        '    print("[molbuilder] stability: CHECKED, stable on the first '
        'SCF (no restart needed).")',
        "elif _MB_STABLE:",
        '    print(f"[molbuilder] stability: CHECKED, reached a stable '
        'solution after {_MB_STABILITY_ROUNDS} restart(s).")',
        "else:",
        '    print(f"[molbuilder] stability: WARNING -- each of '
        '{_MB_STABILITY_MAX} restarts still lowered the energy; the state '
        'reached is not confirmed stable. "',
        '          "The results below may describe a saddle point, not '
        'the ground state. "',
        '          "Continuing because this is advice, not a veto -- but '
        'treat the geometry and any "',
        '          "frequencies as provisional.")',
        "",
    ]
    return out


def _emit_optimization(cfg: PySCFConfig,
                       emit_constraints: bool,
                       names) -> List[str]:
    """The relaxation this deck runs — **one rung, one call**.

    `engines/stages.md` § 1.1a: a PySCF ladder is one deck per stage exactly
    as SIESTA's is (which stages share a job: `execution/job-request.md`
    § 3.3), so a deck carries one rung's targets and there is nothing here to loop
    over.  The reason is *a ladder exists so that somebody looks between the
    rungs*, and a single process running every rung ends once, at the end.

    The rung hands the next one exactly what SIESTA's does: the geometry
    (``<JOB>_optimized.xyz``) and the converged density (``<JOB>.chk``), both in
    PySCF's warm-file vocabulary, and both read back by a rung whose ``restart``
    says ``continue``.

    The six convergence targets come through the one door, so each arrives with
    the catalogue's explanation of what it does and what this project set it to.
    """
    v = cfg.verbose_comments

    # THE SIX TARGETS ARE NOT WRITTEN HERE.  ``GEOMETRY_SECTION`` is a member of
    # the layout, above this block, so the framework walks it and knows what it
    # said to write -- which is what lets the check gate ask whether each target
    # survived into the file.  A branch is a reason to OMIT a member, not to hide one: `spec_for` holds the
    # config and answers which (`script-preparation.md` § 4.2, *The
    # membership rule*).
    out: List[str] = [""]
    if v:
        out.append("# One relaxation: this deck IS one stage of the ladder.")
        out.append(f"# The ladder lives in {TASK_FILE} and runs as separate "
                   f"jobs,")
        out.append("# so that a person can look at this geometry before")
        out.append("# spending anything on the next stage.")
    # THE ONE RELAXATION FUNCTION both PySCF decks run (`relax_policy.relax`,
    # `engines/pyscf.md` § 3), imported at the top of the script: it asks
    # geomeTRIC whether it converged -- `optimize()` cannot say -- and
    # applies this rung's on_nonconvergence to the answer.
    from .relax_policy import policy_of
    policy = policy_of(cfg)[0]
    if v:
        out += _sc.parameter("on_nonconvergence", "pyscf").note()
        if policy == "continue":
            out += _sc.parameter("geom_continue_retries", "pyscf").note()
    out.extend(_layout.policy_constants(cfg))
    # THE WALL (`engines/pyscf.md` § 3.9): the deadline the run script's
    # environment states, or none -- read once, kept by the relaxation and
    # by the SCF after it.
    out.append("_MB_WALL_DEADLINE = _mb_wall_deadline()")
    out.append("mol_eq, _GEOM_CONVERGED = _mb_relax(")
    out.append(f"        mf, {', '.join(_layout.POLICY_CONSTANTS)},")
    out.append("        deadline = _MB_WALL_DEADLINE,")
    if cfg.save_optimized_xyz:
        # EVERY STEP'S GEOMETRY, KEPT, as SIESTA keeps its `.XV` (user,
        # 2026-10-06): a rung stopped at its step limit or its wall leaves
        # where it got to, and launching it again continues from it -- the
        # `_optimized.xyz` read above.  The converged one is written over
        # it at the end.  A rung that stopped hands nothing to the next: a
        # hand-over takes only a run the status door calls finished
        # (`job-system.md` § 5.4).
        out.append("        keep = lambda _m: _save_structure("
                   f"_m, _mb_outfile({run_file_expr(names, PYSCF_OPTIMIZED)}), "
                   f"{WORDS_NAME}[{_REACHED_AS[0]!r}]),")
    # WHETHER THE RUN RESUMES IS `restart`'S ANSWER (`identity.continues`,
    # `run-identity.md` § 4), whatever is kept per step: a produce item
    # decided it until 2026-10-18.
    out.append(f"        resumable = {bool(continues(cfg))},")
    out.extend(_layout.geom_kwargs())
    if emit_constraints:
        out.append("        constraints           = _FROZEN_CONSTRAINTS_PATH,")
    if cfg.write_trajectory:
        # The rung's own trajectory name: the one name this script chooses
        # for itself says which rung it is (`stages.md` § 1.1a, consequence
        # 1).
        # THE PREFIX IS DERIVED FROM THE ROLE, not assembled beside it
        # (`job-contracts.md` § 2.2a).  Compose the name the file will HAVE,
        # then take off the tail geomeTRIC is going to add: what is left is the
        # prefix, and it cannot disagree with the role by construction.
        out.append(f"        prefix                = "
                   f"_mb_outfile({geometric_prefix_expr(names)}),")
    if cfg.write_molwatch_log:
        out.append("        callback              = _molwatch.opt_step_hook,")
    out.append("    )")
    if cfg.write_molwatch_log:
        # THE RELAXATION'S OWN VERDICT, into the log's footer
        # (`MolwatchEmitter.relaxed`), so the run's ending states geometry
        # yes / NO as SIESTA's does (`web/results.md` § 2.4; 2026-10-18).
        out.append("_molwatch.relaxed(bool(_GEOM_CONVERGED))")
    out.append("")
    if v:
        out.append("# Re-converge the SCF at the relaxed geometry.  The")
        out.append("# relaxation's own SCFs ran on PySCF's scanner, a copy, so")
        out.append("# `mf` holds no density there: this starts from `mf`'s own")
        out.append("# density when it has one -- an open-shell run's stability")
        out.append("# check leaves one, at the input geometry -- else from the")
        out.append("# initial guess, and it is the state the answer below is")
        out.append("# read from.")
    # ...NONE PAST THE WALL (`engines/pyscf.md` § 3.9): a relaxation the
    # wall stopped ends normally, its geometry kept, no SCF after it.
    out.append("if not _mb_past_wall(_MB_WALL_DEADLINE):")
    out.append("    dm_prev = (mf.make_rdm1()")
    out.append("               if mf.mo_coeff is not None and mf.mo_occ is not None")
    out.append("               else None)")
    out.append("    mf.reset(mol_eq)")
    out.append("    mf.kernel(dm0=dm_prev)")
    out.append('    print(f"\\nFinal energy: {mf.e_tot:.8f} Hartree")')
    return out


def emit_molwatch_emitter(v: bool, cfg: "PySCFConfig", names,
                           frozen_atoms=()) -> List[str]:
    """The lines that open this rung's ``.molwatch.log`` and close it: the
    writer, molbuilder's own :class:`~molbuilder.trajectory_log.emitter.
    MolwatchEmitter`, constructed -- the script imports the class from
    ``mb_pyscf.pyz`` (:func:`emit_bundle_imports`) -- and the hooks that
    write the log's end lines at exit.

    ``names`` are the rung's (`runfiles.RunNames`), and they reach two
    things: the log's own filename (:func:`run_file_expr`) and, by their
    stage token, the one entry of its convergence-target map.  The engine
    and the writer the log's header names are the deck's words
    (:func:`emit_words`), handed by keywords the same-calculation reading
    sets aside, so the constructor compares as it did before the deck told
    them (`engines/pyscf.md` § 4, § 8).

    The emitter is instantiated **early** -- before the relaxation -- so the
    log file (header + initial-preview block) exists from the moment the
    script starts running.  A rung can take hours on a real molecule; without
    this ordering the Watch tab would have no file to load until it finished,
    defeating the "live trajectory" promise.

    Hooks are wired once on the production mf:

      * ``mf.callback = _molwatch.scf_cycle_hook``   (every SCF cycle)
      * ``relax(mf, ..., callback=_molwatch.opt_step_hook)`` (every
        accepted opt step)

    Block layout, parser tolerance, and other contract details are
    documented on the class itself.
    """
    out: List[str] = []
    out.append("")
    out.append("# ============================================================")
    out.append("#  Unified molwatch log emitter (additive, single-file view)")
    out.append("# ============================================================")
    if v:
        out.append("# molbuilder's MolwatchEmitter, imported at the top of this")
        out.append("# script, writes one self-contained, marker-delimited")
        out.append("# record per accepted opt step to the molwatch log named in")
        out.append("# the manifest above (the stage's own")
        out.append(f"# <JOB>_<NN>_<stage>{ROLE_MOLWATCH}).  molwatch reads "
                   f"this")
        out.append("# file directly (no sibling-file discovery needed) and shows")
        out.append("# trajectory + energy + force + per-cycle SCF residual plots.")
        out.append("#")
        out.append("# All standard PySCF/geomeTRIC outputs are kept untouched;")
        out.append("# this is purely additional.  Disable via cfg.write_molwatch_log =")
        out.append("# False at generation time if you don't want it.")
    # Instantiate as early as possible (BEFORE the relaxation) so
    # the log file -- with header + initial-preview block -- exists
    # the moment the script starts running.  Otherwise a long rung
    # (which can take hours on a real molecule) would mean the
    # user has nothing to load on the Watch tab until that stage
    # finishes.  The SCF callback is wired on the production mf below.
    # This rung's log takes the basename of the deck that produced it, and
    # that is ONE rule rather than two (`stages.md` § 7) -- so the name comes
    # from the stage's names rather than being spelled again here, decided
    # at render (:func:`run_file_expr`).
    # Convergence targets for the molwatch header.  ONE entry, because one
    # deck is one rung (§ 1.1a): the values are this config's own, already
    # resolved by `prep` from the description ⊕ this stage's overrides.  The
    # molwatch parser keys them as
    # ``runtime_info["convergence_targets"][<stage>][<leaf>]``; the one
    # reader of the block (`trajectory_log.keys.targets_of`) takes the
    # one stage's leaf, and the watch door serves it to the page as said.
    #
    # The key is the stage TOKEN, the same string this log's own filename
    # carries, so a log and the targets inside it name the rung identically.
    #
    # All six geomeTRIC criteria go in, not a subset: the Results-tab
    # inspector draws a threshold line for any of the five convergence checks
    # (max-grad, RMS-grad, max-displ, RMS-displ, energy-step) plus the two
    # iteration caps, and a value that never reaches the log is a value the
    # user set and no plot shows.
    #
    # geomeTRIC's gmax is in Ha/Bohr; convert to eV/Å (the unit the
    # Results-tab force plot uses) so the threshold lines land on
    # the right y-value.  The ASE convention, named in `constants` /
    # NIST historical convention -- the factor MolwatchEmitter writes the
    # forces with.  dmax / drms are already in Angstrom
    # (geomeTRIC's source, not its docs); etol is Hartree -> eV for
    # symmetry with the force plot.
    _ha_bohr_to_ev_ang = _HARTREE_BOHR_EV_ANG_ASE
    _max_force_eV = float(cfg.geom_gmax) * _ha_bohr_to_ev_ang
    _rms_force_eV = float(cfg.geom_grms) * _ha_bohr_to_ev_ang
    _energy_tol_eV = float(cfg.geom_etol) * _HARTREE_EV
    # THE KEYS ARE THE LOG'S OWN (`trajectory_log.keys`, one home), the
    # block nested by this rung's token as every writer writes it.
    from ..trajectory_log import keys as _K
    _leaves = ((_K.MAX_FORCE_TOL, _max_force_eV),
               (_K.RMS_FORCE_TOL, _rms_force_eV),
               (_K.MAX_DISPL, float(cfg.geom_dmax)),
               (_K.RMS_DISPL, float(cfg.geom_drms)),
               (_K.ENERGY_STEP_TOL, _energy_tol_eV),
               (_K.MAX_SCF_ITER, int(cfg.scf_max_cycle)),
               (_K.MAX_GEOM_ITER, int(cfg.geom_max_steps)))
    out.append(f"{TARGETS_NAME} = {{")
    out.append(f"    {names.stage!r}: {{")
    for _k, _v in _leaves:
        out.append(f"        {_k!r}: {_v!r},")
    out.append("    },")
    out.append("}")
    # THE ATOMS THIS RUN HOLDS go into its log's header (`model/parse.md`
    # § 5.3): the run states them, as a SIESTA run's `.out` does.
    out.append(f'_molwatch = _mb_MolwatchEmitter('
               f'_mb_outfile({run_file_expr(names, ROLE_MOLWATCH)}), '
               f'JOB, mol, engine={WORDS_NAME}[{LOG_ENGINE_WORD!r}], '
               f'generator={WORDS_NAME}[{LOG_WRITER_WORD!r}], '
               f'runtime_info={RUNTIME_NAME}, '
               f'convergence_targets={TARGETS_NAME}, '
               f'frozen_atoms={sorted(int(i) for i in frozen_atoms)!r}, '
               # ITS ATOMS' INDICES (`model/atom-index.md` § 5): PySCF sorts
               # nothing, so its run lists them as the user did.
               f'atom_index_map=_mb_AtomIndexMap.of_engine_record('
               f'None, mol.natm).to_dict())')
    out.append("")
    # THE END LINES the watch UI reads for its Finished / Error badge --
    # authoritative when present, not a stall heuristic -- written at exit
    # by the writer itself (`MolwatchEmitter.conclude_at_exit`).
    out.append("_molwatch.conclude_at_exit()")
    out.append("")
    return out


def _emit_molwatch_callback_wire(mf_var: str) -> str:
    """One-line snippet that wires a per-cycle SCF callback to the
    given mean-field object.  Called once on the production mf so the
    molwatch log captures every SCF iteration this rung runs."""
    return f"{mf_var}.callback = _molwatch.scf_cycle_hook"


def sidecar_for(struct: Structure) -> dict:
    """The sidecar a run's saved geometry carries, from the codec that owns it.

    ONE call, so the pair a run writes and the pair `Save to project` writes
    are made by the same code.  The coordinates it lands beside are the
    engine's (``mol`` is built from ``cell.to_engine``), so it states the
    engine's origin, ``engine_offset = 0`` (`model/structure-periodicity.md`
    § 6.0, *A stated offset*: every save of a run's output); the design's own
    offset would place those coordinates a second time.  Imported inside the
    function because the codec pulls in the parse stack and this module is
    imported by the deck composer on every render.
    """
    from ..parse.dirs.run_info import info_without_run_records
    from ..workingcopy_structure import StructureCodec
    # AND THE INPUT'S RUN RECORDS STAY BEHIND (`info_without_run_records`):
    # this run's pairs are the relaxed geometry, another run's, and the
    # input snapshot in the engine's frame, whose coordinates the input
    # record's fingerprint does not describe (`engines/pyscf.md` § 2).
    info = info_without_run_records(struct.info)
    # IN THE ENGINE'S FRAME, by the one rule (`Structure.in_engine_box`), in
    # the box it has.
    sidecar = StructureCodec().pair(
        struct.replace(info=info).in_engine_box(
            struct.cell, struct.axis_kind)).sidecar
    # A DECK CARRIES NO ATOM INDEX MAP OF ITS OWN (`model/atom-index.md` § 5):
    # its ATOM-METADATA block states its order; each pair the run writes states
    # its own map (`StructureCodec.write_moved`).
    from ..atom_permutation import MAP_KEY
    return {k: v for k, v in sidecar.items() if k != MAP_KEY}


def emit_outfile_helper() -> List[str]:
    """``_mb_outfile(name)`` -- where a PySCF deck writes each output: BESIDE
    THE SCRIPT, whatever the process's working directory.  The one
    definition, emitted into every PySCF deck.

    Why beside the script: PySCF and geomeTRIC may change directory during an
    optimisation (geomeTRIC builds scratch in a temp dir; PySCF's
    ``mol.build()`` writes the ``.log`` relative to the cwd at ``gto.M()``
    time), and a person may run ``python myjob.py`` from another folder.  The
    wrapper runs a deck from its run folder, but the deck must be robust
    when invoked directly too, so it lands all of its outputs next to
    itself.

    ``absolute()``, never ``resolve()``: the run folder owns everything the
    run produces (`project-layout.md` § 1), and ``absolute()`` anchors beside
    the path that was INVOKED -- the run's own copy of the deck -- where
    ``resolve()`` would follow a link a person made to it out of the run.
    """
    return ["from pathlib import Path as _MB_Path",
            "_MB_SCRIPT_DIR = _MB_Path(__file__).absolute().parent",
            "def _mb_outfile(name):",
            "    p = _MB_Path(name)",
            "    return str(p if p.is_absolute() else _MB_SCRIPT_DIR / p)",
            ""]


def run_settings_block_names() -> dict:
    """``{item: its name in the block}`` -- every run setting a PySCF script
    carries (`template.run_settings`), named as the item, upper case:
    ``THREADS``, ``USE_GPU``, ``GPU_COUNT``, ``MAX_MEMORY_MB``,
    ``WALL_SLACK``."""
    from ..template import run_settings
    return {name: name.upper() for name in sorted(run_settings("pyscf"))}


def emit_run_settings_block(cfg) -> List[str]:
    """THE RUN-SETTINGS BLOCK (`execution/job-contracts.md` § 3.1): a PySCF
    script's first lines after its docstring, before its first import --
    every run setting it carries, the job request's run card's value or the
    catalogue's default, which every other line reads by name.  What the
    same-calculation door sets aside for a PySCF script
    (`execution/job-request.md` § 6)."""
    from ..deck_record import BLOCK_RUN_SETTINGS, begin_marker, end_marker
    out = ["# The run settings this script runs with -- the job request's "
           "run card,",
           "# else the catalogue's default (execution/job-request.md § 4).  "
           "Every line",
           "# below reads them here, by name.",
           begin_marker(BLOCK_RUN_SETTINGS)]
    for name, var in run_settings_block_names().items():
        value = getattr(cfg, name, None)
        if name == "max_memory_mb":
            # A CAP LEFT UNSET IS NO CAP (`template.md` § 2): `None`.
            value = int(value) if value else None
        elif isinstance(value, bool) or value is None:
            pass
        elif isinstance(value, (int, float)):
            value = int(value)
        out.append(f"{var} = {value!r}")
    out += [end_marker(BLOCK_RUN_SETTINGS), ""]
    return out


def emit_script_head() -> List[str]:
    """Every PySCF deck's first lines after its run settings: the deck's
    anchor (:func:`emit_outfile_helper`), ``mb_pyscf.pyz`` on its import
    path (:func:`emit_bundle_path`), and the run's threads --
    ``THREADS``, the run's own count, or ``None`` to take the allocation's
    -- sized, with
    BLAS capped, before numpy is imported (`runtime_info.cap_threads`), from
    a member that imports only the standard library.  It imports the rest of
    the run's set-up from that member here too: the facts the run records
    (:func:`emit_runtime_facts`) and the GPU's probe (:func:`emit_gpu_probe`).
    Everything else the deck imports from the bundle comes after numpy's own
    import (:func:`emit_bundle_imports`): a member importing numpy ahead of
    the caps would start its BLAS on every core (`engines/pyscf.md` § 3)."""
    from ..runtime_info import cap_threads, probe_gpu, runtime_facts
    return (emit_outfile_helper() + emit_bundle_path()
            + emit_bundle_imports(cap_threads, runtime_facts, probe_gpu)
            + ["# This run's threads, and every BLAS capped at one -- before "
               "numpy loads",
               "_MB_REQUESTED_THREADS, _MB_PHYS_CORES = "
               "_mb_cap_threads(THREADS)",
               ""])


def emit_runtime_facts() -> List[str]:
    """``_RUNTIME_INFO`` -- what the run records about itself as it starts
    (`runtime_info.runtime_facts`), which the result writers copy out and
    the steps after add to.  After :func:`emit_script_head`, whose thread
    count it reports; its memory cap and GPU ask the block's."""
    return [f"{RUNTIME_NAME} = _mb_runtime_facts(",
            "    _MB_REQUESTED_THREADS, _MB_PHYS_CORES,",
            "    max_memory_mb=MAX_MEMORY_MB, gpu_requested=bool(USE_GPU))",
            ""]


def emit_pyscf_threads() -> List[str]:
    """PySCF's own thread pool sized to the run's count -- after PySCF is
    imported, because the variables :func:`emit_script_head` set are read
    when a module loads, and ``pyscf.lib.num_threads(N)`` is the setter for
    one already loaded -- and the size it took, recorded."""
    return ["# PySCF's own pool, sized after its import: the variables are",
            "# read when a module loads; lib.num_threads(N) is the setter after.",
            "from pyscf import lib as _pyscf_lib",
            "_pyscf_lib.num_threads(_MB_REQUESTED_THREADS)",
            f"{RUNTIME_NAME}['n_threads_pyscf'] = int(_pyscf_lib.num_threads())",
            ""]


def emit_gpu_probe() -> List[str]:
    """``_USING_GPU`` -- the GPU this run asked for (the block's
    ``USE_GPU``), probed when the run starts, on the node that runs it
    (`runtime_info.probe_gpu`): found, or the run stops, with no CPU
    fallback (`execution/gpu.md` G6)."""
    return ["# The GPU, when this run asks for it: found, or the run stops --",
            "# no CPU fallback (`runtime_info.probe_gpu`).",
            f"_USING_GPU = _mb_probe_gpu({RUNTIME_NAME}) if USE_GPU else False",
            ""]


def emit_bundle_path() -> List[str]:
    """``mb_pyscf.pyz`` -- beside the script, found as its outputs are
    (``_MB_SCRIPT_DIR``, :func:`emit_outfile_helper`) -- put on the import
    path, or the run stopped right there with a sentence saying it is
    missing (`engines/pyscf.md` § 3)."""
    from ..runfiles import PYSCF_BUNDLE
    return ["# molbuilder's own code this script runs, from the file beside it",
            f"_MB_BUNDLE = _MB_SCRIPT_DIR / {PYSCF_BUNDLE!r}",
            "if not _MB_BUNDLE.is_file():",
            "    raise SystemExit(f'{_MB_BUNDLE} is missing: this script imports '",
            "                     'molbuilder code from it, and it must sit '",
            "                     'beside the script')",
            "import sys as _mb_sys",
            "_mb_sys.path.insert(0, str(_MB_BUNDLE))",
            ""]


def emit_bundle_imports(*objects) -> List[str]:
    """Each of ``objects`` imported from ``mb_pyscf.pyz``, which
    :func:`emit_script_head` has put on the import path.

    Each object is molbuilder's own -- a function, a class, or a module
    imported whole for its values -- and the module it is imported from is
    the one it TRAVELS as, read off the bundle's members (`runwrap.members`),
    and one of the bundle's starting modules (`runwrap.BUNDLES`): the line names
    exactly what the bundle holds, and an object that does not travel is
    refused here, at render, rather than on the machine that runs the job.
    Each is bound as ``_mb_<its name>``, molbuilder's prefix in a deck, so an
    import of ours never takes a name the engine owns (`engines/pyscf.md`
    § 3).
    """
    import types
    from ..runfiles import PYSCF_BUNDLE
    from ..runwrap import bundle, members
    starts = set(bundle(PYSCF_BUNDLE).starting_modules)
    shipped = {module: name[:-len(".py")]
               for name, module in members(PYSCF_BUNDLE).items()
               if module in starts}
    out: List[str] = []
    for obj in objects:
        # A MODULE is imported whole -- its values read by their own names
        # (`_mb_constants.BOHR_ANGSTROM`); a function or class by its name.
        module = (obj.__name__ if isinstance(obj, types.ModuleType)
                  else obj.__module__)
        if module not in shipped:
            raise ValueError(
                f"{module} is not one of the modules the PySCF script "
                f"imports from {PYSCF_BUNDLE}: add it to that bundle's "
                f"starting modules (runwrap.BUNDLES)")
        out.append(f"import {shipped[module]} as _mb_{shipped[module]}"
                   if isinstance(obj, types.ModuleType) else
                   f"from {shipped[module]} import {obj.__name__} "
                   f"as _mb_{obj.__name__}")
    return out + [""]


def docstring_words(text: str) -> str:
    """``text`` as one line inside a script's opening docstring, reading
    unchanged in ``__doc__``: a line break folded into a space
    (`structure.one_line`), and every backslash and double quote escaped, so
    no title closes the docstring (a ``\"\"\"``) or breaks it (a ``\\N``).
    Both PySCF scripts' headers write a person's words through it."""
    return one_line(text).replace("\\", "\\\\").replace('"', '\\"')


def emit_run_with(names) -> List[str]:
    """How a PySCF deck's header says to run it -- one block for both decks:
    the managed launch from the calculation's folder, the stage by its name
    through the one printer (`identity.deck_launch`, `job-system.md`
    § 5.3), the one that starts its run script; and PySCF driven directly,
    outside molbuilder, its stdout under the stage's own name for it
    (`runfiles.RunNames.name`)."""
    from ..identity import LAUNCH_MODE_NOTE, deck_launch
    out = ["Run with -- the managed way, and the usual one, from the "
           "calculation's folder:"]
    out.extend(f"    {line}" for line in deck_launch(names.stage))
    out.append(f"    {LAUNCH_MODE_NOTE}")
    out.append("")
    out.append("    The run script beside this file is self-contained: it runs")
    out.append("    unattended in a shell that inherits nothing, so it bakes")
    out.append("    in the environment activation, sizes the threads, tees")
    out.append("    the output, traps the scheduler's SIGTERM, and records")
    out.append("    where and when it ran (`running-a-job.md` section 2).")
    out.append("")
    out.append("Or drive PySCF yourself, with the bundles beside this deck:")
    # THE ROLE PySCF'S OWN STDOUT HAS, not SIESTA's: every reader
    # dispatches on the role (`model/parse.md` § 5.5).
    # THE ENV'S OWN PYTHON, by its path (`installation.md` M6): after an
    # activation a bare `python` can still be a site's own.
    out.append(f'    "${{CONDA_PREFIX:?}}/bin/python" '
               f"{names.name(deck_role('pyscf'))} > "
               f"{names.name(PYSCF_STDOUT_ROLE)} 2>&1")
    out.append("")
    out.append("    Perfectly good, and the reason the plain invocation is")
    out.append("    still written here -- but then the environment, the")
    out.append("    redirection and the signal handling are yours: activate")
    out.append("    the env first, nothing records the run, and nothing")
    out.append("    cleans up if the job is killed.  (A progress log this")
    out.append("    script writes is written either way, so a run started")
    out.append("    by hand is still watchable.)")
    return out


def emit_outputs_block(names, *,
                       log: bool, chk: bool, initial: bool, optimized: bool,
                       trajectory: bool, progress_log: bool, held: bool,
                       spectra: bool = False) -> List[str]:
    """The ``Outputs:`` block of a PySCF deck's header: exactly the files
    this run writes for its settings (`engines/pyscf.md` § 2), named as the
    deck names them -- by the stage's names (`runfiles.RunNames`), the
    run's own -- one list for both decks, each saying which of its settings
    is on.  The engine's own restart files (``.chk``, ``_optimized.xyz``)
    are named on the label alone, as their rows say: they cross rungs."""
    out = ["Outputs:"]
    if spectra:
        out.append(f"    {names.name(ROLE_SPECTRA)}   -- the result, "
                   f"replaced atomically at each phase")
    if log:
        out.append(f"    {names.name(ROLE_LOG)}   -- pyscf verbose log")
    if chk:
        out.append(f"    {names.name(PYSCF_CHK)}   -- checkpoint (DM, mol)")
    if initial:
        out.append(f"    {names.name(ROLE_INITIAL)} + .molstruct.json   -- "
                   f"the input coordinates, as a pair")
    if optimized:
        out.append(f"    {names.name(PYSCF_OPTIMIZED)} + .molstruct.json   -- the "
                   f"relaxed coordinates, as a pair")
    if trajectory:
        out.append(f"    {names.name(ROLE_GEOM_TRAJ)}   -- this stage's "
                   f"trajectory (multi-frame XYZ)")
    if held:
        out.append(f"    {names.name(ROLE_CONSTRAINTS)}   -- the held atoms, "
                   f"in geomeTRIC's format")
    if progress_log:
        out.append(f"    {names.name(ROLE_MOLWATCH)}   -- the "
                   f"progress log: each step's coordinates, energy (eV), "
                   f"forces (eV/Ang) and SCF cycles, read by the Results tab")
    return out


def emit_constraints_file(frozen, names, indent: str = "") -> List[str]:
    """The lines that write the held atoms to the run's ``.constraints.txt``
    (``names``: `runfiles.RunNames`, through :func:`run_file_expr`) in
    geomeTRIC's own format -- ``$freeze`` / ``xyz <1-based>`` -- and bind
    its path for the relaxation: one writer for both decks.  Its comment
    line names the read the set came from, the structure's one read of the
    atoms held (``Structure.held_atoms``, `model/structure-annotations.md`
    § 2)."""
    from ..engine_atom_index import geometric_numbering
    ids = ",".join(str(geometric_numbering(i)) for i in frozen)
    return [f"{indent}# Source: Structure.held_atoms = {list(frozen)!r}  "
            f"(0-based)",
            f'{indent}_FROZEN_CONSTRAINTS_PATH = _mb_outfile('
            f'{run_file_expr(names, ROLE_CONSTRAINTS)})',
            f'{indent}with open(_FROZEN_CONSTRAINTS_PATH, "w") as _fh:',
            f'{indent}    _fh.write("$freeze\\n")',
            f'{indent}    _fh.write("xyz {ids}\\n")']


#: What each geometry a script saves says of itself on its ``.xyz`` comment
#: line, by role -- the key the script's words hold it under
#: (:func:`emit_words`), and the words: both decks save these two.
_SAVED_AS = {ROLE_INITIAL:    ("initial_geometry", "Initial geometry (input)"),
             PYSCF_OPTIMIZED: ("optimized_geometry",
                               "Optimized geometry (PySCF)")}

#: ...and what the optimized geometry says while the relaxation goes on.
_REACHED_AS = ("reached_geometry", "Geometry reached (PySCF, relaxing)")
#: ...and once the relaxation stopped short of its criteria.
_STOPPED_AS = ("stopped_geometry",
               "Geometry reached (PySCF, the relaxation did not converge)")


#: THE PROGRESS LOG'S ENGINE AND WRITER as the deck hands them its writer
#: (`engines/pyscf.md` § 4): keys of the words, which a call takes by a
#: keyword the same-calculation reading sets aside
#: (`script_input.script_lines`).
LOG_ENGINE_WORD, LOG_WRITER_WORD = "progress_log_engine", "progress_log_writer"


def emit_words(writer: str) -> List[str]:
    """``_MB_WORDS`` (`pyscf.script_input.WORDS_NAME`) -- the words the run
    says, in its result, to a call and on the geometries it saves: each
    message put there where it is composed and read from there where it is
    used, so a release that words it otherwise changes no statement that
    computes (`execution/job-request.md` § 6).  It opens with the comment
    line of each geometry a PySCF deck may save (:data:`_SAVED_AS`,
    :data:`_REACHED_AS`, :data:`_STOPPED_AS`), whichever this one saves, and
    the engine and the ``writer`` -- the deck's name, its spec's
    ``created_by`` -- its progress log's header names (:data:`LOG_ENGINE_WORD`,
    :data:`LOG_WRITER_WORD`)."""
    said = [*_SAVED_AS.values(), _REACHED_AS, _STOPPED_AS,
            (LOG_ENGINE_WORD, "pyscf"), (LOG_WRITER_WORD, writer)]
    return [f"{WORDS_NAME} = {{",
            *(f"    {key!r}: {words!r}," for key, words in said),
            "}", ""]


def emit_save_call(mol: str, role: str, names, indent: str = "") -> str:
    """The line that saves ``mol``'s geometry as ``role``'s pair through the
    script's ``_save_structure`` (:func:`emit_save_helper`) -- one spelling of
    the call, the file (``names``: `runfiles.RunNames`, through
    :func:`run_file_expr`) and its comment line for both decks."""
    return (f'{indent}_save_structure({mol}, '
            f'_mb_outfile({run_file_expr(names, role)}), '
            f'{WORDS_NAME}[{_SAVED_AS[role][0]!r}])')


def emit_title_by_verdict(converged: str, indent: str = "") -> str:
    """The line that words the relaxed geometry's comment line by the
    relaxation's verdict -- ``converged``, the script's name for it -- before
    its save (:func:`emit_save_call`): optimized where geomeTRIC's criteria
    were met, else where it stopped (:data:`_STOPPED_AS`; `engines/pyscf.md`
    § 3, F12's review, D10).  An assignment into the words
    (`script_input.WORDS_NAME`), which a launched stage's same-calculation
    reading sets aside: the words are no part of what is computed."""
    key = _SAVED_AS[PYSCF_OPTIMIZED][0]
    return (f"{indent}{WORDS_NAME}[{key!r}] = ({WORDS_NAME}[{key!r}] if "
            f"{converged} else {WORDS_NAME}[{_STOPPED_AS[0]!r}])")


def emit_sidecar_constant(sidecar: dict) -> List[str]:
    """``_MB_SIDECAR`` -- the run's structure as its sidecar payload, what
    ``StructureCodec().pair(struct).sidecar`` produced at compose time
    (:func:`sidecar_for`): the labels, the held atoms, the cell and
    periodicity, the identity columns, as the run was given them -- never a
    second derivation at run time.  Every pair the run writes carries it
    (:func:`emit_save_helper`), and a vibration result states its structure
    from it (`spectra.pyscf_vibration.equilibrium_structure`)."""
    return ["# The run's structure as its sidecar payload, from molbuilder's own",
            "# structure codec at compose time (engines/pyscf.md 3).",
            f"{SIDECAR_NAME} = {sidecar!r}",
            ""]


def emit_save_helper(v: bool) -> List[str]:
    """``_save_structure(mol, path, comment)`` -- every geometry the run saves
    is written as a PAIR, the ``.xyz`` and its ``.molstruct.json``, by the
    structure codec itself (:meth:`StructureCodec.write_moved`), which the
    script imports from ``mb_pyscf.pyz`` (:func:`emit_bundle_imports`), with
    the sidecar the deck carries (:func:`emit_sidecar_constant`);
    ``write_moved`` renews its ``geometry_hash``, made over the coordinates
    that moved, its atom index map and its ``created_at``
    (`sidecars.molstruct.renewed`).

    **A bare ``.xyz`` is never written** (user ruling, 2026-09-22: *"All
    structured data goes through the structure API, which never writes just
    XYZ.  We should never write bare XYZ files.  Period."*).
    """
    out: List[str] = []
    out.append("# ============================================================")
    out.append("#  Helper: structure PAIR writer (.xyz + .molstruct.json)")
    out.append("# ============================================================")
    if v:
        out.append("# Writes the pair, never a bare .xyz: the labels, cell and")
        out.append("# periodicity travel with every geometry this run produces,")
        out.append("# so the next calculation can read them back.  The codec")
        out.append("# writes the pair, re-pinning the hash to the document it")
        out.append("# writes.")
    out.append("def _save_structure(mol_obj, path, comment):")
    out.append("    _mb_StructureCodec().write_moved(")
    out.append("        path, [mol_obj.atom_symbol(i) for i in range(mol_obj.natm)],")
    out.append(f"        mol_obj.atom_coords(unit='Ang'), {SIDECAR_NAME}, "
               f"comment=comment)")
    out.append("    print(f'Wrote {path} + its .molstruct.json')")
    out.append("")
    return out


def _emit_troubleshooting_block(cfg: PySCFConfig, *, state) -> List[str]:
    """Hints for a deck that misbehaves, each that suggests a value of a
    setting beside THIS deck's own value of it, as the deck writes it; a
    setting that enters nothing here (Hartree-Fock's functional and grid,
    `template.inactive_settings`) offers no hint.  Each deck attribute is
    the item's own (`layout.keyword`)."""
    import dataclasses
    from ..template import STATE_ITEMS, inactive_settings
    # THE DECK'S OWN VALUES, the electronic state's answers among them.
    deck = dataclasses.replace(cfg, **{name: getattr(state, name).value
                                       for name in STATE_ITEMS})
    off = inactive_settings(deck, engine="pyscf")

    def _hint(item: str, said: str, why: str = "") -> Optional[str]:
        """One hint: what to set, why, and what this deck holds now."""
        if item in off:
            return None
        held = (f"this deck: "
                f"{_layout.as_written(item, getattr(deck, item))!r}")
        return f"#   * {said:<30} ({why + '; ' if why else ''}{held})"

    def _attr(item: str, value: str, why: str = "") -> Optional[str]:
        """A hint naming the deck attribute the item sets."""
        return _hint(item, f"{_layout.keyword(item)} = {value}", why)

    def _item(item: str, value: str, why: str = "") -> Optional[str]:
        """A hint naming the template item, set where it is described."""
        return _hint(item, f"cfg.{item} = {value}", why)

    return [line for line in [
        "",
        "# ============================================================",
        "# TROUBLESHOOTING / TUNING HINTS",
        "# ============================================================",
        "#",
        "# SCF won't converge:",
        _attr("level_shift", "0.2", "Hartree, lifts virtuals"),
        _attr("scf_max_cycle", "300"),
        _attr("scf_init_guess", "'atom'", "more diffuse start"),
        _attr("diis_space", "12"),
        _attr("damp", "0.3", "start, then 0"),
        "#",
        "# Open-shell / radical:",
        _hint("spin_treatment", "spin_treatment = unrestricted"),
        _hint("unpaired_electrons", "unpaired_electrons = N",
              "N = 2S, the number of unpaired electrons"),
        "#   * after SCF: mf.stability()",
        "#",
        "# Forces look noisy / anisotropic:",
        _item("grid_level", "5", "denser DFT grid"),
        _item("scf_conv_tol", "1e-10", "tighter SCF"),
        "#",
        "# Job too slow:",
        _item("basis", "'def2-SVP'"),
        _item("density_fit", "True"),
        _hint("functional", "functional = 'PBE'", "pure GGA, 2-3x faster"),
        "#   * raise OMP_NUM_THREADS / MKL_NUM_THREADS",
        "#",
        "# Geometry optimization oscillates:",
        "#   * Go back to the state saved before this stage's prep,",
        "#     loosen its gmax / grms, and prep it anew",
        f"#   * Add a looser warm-up stage ahead of it in {TASK_FILE}",
        "#   * Raise this stage's geom_max_steps",
        "#",
        "# Charged / open-shell anions need diffuse functions:",
        _item("basis", "'aug-cc-pVDZ' or 'def2-SVPD'"),
        _item("scf_conv_tol", "1e-10"),
    ] if line is not None]
