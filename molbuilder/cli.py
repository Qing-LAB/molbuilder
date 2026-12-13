"""molbuilder command-line entry point.

Subcommands:
    molbuilder peptide ARNDC --out file.xyz
    molbuilder dna ATGCATGC --out file.xyz
    molbuilder rna AUGCAUGCAU --out file.xyz
    molbuilder smiles "c1ccccc1" --out benzene.xyz
    molbuilder name "1,4-benzenedithiol" --out bdt.xyz
    molbuilder describe --structure P/structure/in.xyz \
        --bundle P/optimization/calc --engine siesta \
        --calculation optimization --stage-strategy publishable
    molbuilder serve start --port 8000
    molbuilder watch parse run.molwatch.log
    molbuilder watch tail run.molwatch.log

The CLI is built on click.  ``main(argv)`` is the entry point used by
``project.scripts``; tests call it directly with an explicit argv list.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys

import tempfile
from pathlib import Path
from typing import Iterator, Optional, Sequence

import click

from .builders import GENERATORS
from .builders.backends import (BACKENDS, DEFAULT_FORM, DEFAULT_TERMINAL,
                                 KIND_FORMS, TERMINALS)
from .chemistry import BackendUnavailable as _BackendUnavailable
from .chemistry import BuildRefused as _BuildRefused
from .cli_edge import GroupSayingFileRefusals
from .envs._cli import envs_group
from .identity import MODULE, PROG, as_typed
from .runtime_config import RuntimeConfigError, get_tls, read_config
from .serve_daemon import (SHEPHERD_VERB, is_loopback as _is_loopback,
                           url_host as _url_host)
from .atom_permutation import MAP_KEY
from .engine_table import engines as _engines
from .kind_table import kinds as _kinds
from .modify import AXES as _AXES, ORIENT_CENTERS as _ORIENT_CENTERS
from .auth_setup import LISTENER_CHANNEL as _LISTENER_CHANNEL
from .modify import SLAB_GROWS as _SLAB_GROWS
from .modify import SLAB_SEQUENCES as _SLAB_SEQUENCES
from .modify import orient_along_axis as _orient_along_axis


def _defaults_of(op) -> dict:
    """An operation's own defaults, by parameter name -- what an option that
    passes the value straight to it defaults to, never a copy."""
    import inspect
    return {name: p.default
            for name, p in inspect.signature(op).parameters.items()
            if p.default is not inspect.Parameter.empty}


#: `--orient-axis`'s sub-options' defaults: the operation's own.
_ORIENT_DEFAULTS = _defaults_of(_orient_along_axis)
from .vibration import DEFAULT_NODES, OFFERED_NODES
from .runfiles import (CALCDIR_FILE, GITIGNORE_FILE, ROLE_RUNTIME_INFO,
                       SIESTA_XV, TASK_FILE, WARM_FILES_FILE)
from .structure import Structure


# --------------------------------------------------------------------- #
#  stdin support                                                        #
# --------------------------------------------------------------------- #


@contextlib.contextmanager
def _resolve_input_path(path: str) -> Iterator[str]:
    """Yield a real file path the rest of the pipeline can ``.read()``.

    If ``path`` is the literal ``"-"`` (Unix stdin convention), drain
    stdin, sniff XYZ vs PDB from the first non-blank line, write to a
    temp file with the right extension, and yield the temp path.  The
    temp file is removed on context exit.

    The format by the one rule for a text with no name
    (`StructureCodec.format_of_text`).  It handles the realistic stdin sources -- a
    ``molbuilder dna ATGC`` upstream pipes XYZ; a hand-cat'd PDB
    starts with HEADER / TITLE / REMARK / ATOM / HETATM.
    """
    if path != "-":
        yield path
        return
    from .workingcopy_structure import StructureCodec
    text = sys.stdin.read()
    ext = f".{StructureCodec.format_of_text(text)}"
    with tempfile.NamedTemporaryFile(mode="w", suffix=ext, delete=False,
                                     prefix="molbuilder_stdin_") as f:
        f.write(text)
        tmp = f.name
    try:
        yield tmp
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass

def _trajectory_parser_for(resolved):
    """The FileParser for a trajectory artifact, or a clean refusal.

    These verbs hand the result to trajectory code, so they want a file whose
    parser answers a TRAJECTORY.  Two conditions are PERMANENT: a directory
    (`detect()` refuses one by name: a run folder is the run door's) and a
    file whose parser answers something else -- both reach `.frames` and
    raise `AttributeError`.

    **The refusal EXITS rather than raising.**  `watch tail` calls this
    inside a poll loop that treats `ParseError` as transient -- the writer
    may not have flushed enough bytes to be detectable yet -- and sleeps.  A
    permanent condition raised as a `ParseError` there would retry for ever:
    a silent hang.  `SystemExit` cannot be
    swallowed by that `except`, and every verb prints the same
    "Error: ... / exit 2".
    """
    from .parse import detect as _detect
    _refuse_a_directory(resolved)
    parser_cls = _detect(resolved)
    _refuse_what_is_not_a_trajectory(resolved, parser_cls)
    return parser_cls


def _refuse_a_directory(resolved) -> None:
    """A directory is refused, exiting, in the registry's one sentence
    (`parse.registry.directory_refusal`): these verbs read one run
    artifact."""
    from pathlib import Path as _P
    from .parse.registry import directory_refusal
    if _P(resolved).is_dir():
        click.echo(f"Error: {directory_refusal(resolved)}", err=True)
        sys.exit(2)


def _refuse_what_is_not_a_trajectory(resolved, parser_cls) -> None:
    """A file whose parser answers no trajectory is refused, exiting, in the
    one sentence (`parse.types.trajectory_refusal`)."""
    from .parse.types import trajectory_refusal
    said = trajectory_refusal(parser_cls, str(resolved))
    if said is not None:
        click.echo(f"Error: {said}  These verbs read a run's frames.",
                   err=True)
        sys.exit(2)


# --------------------------------------------------------------------- #
#  Shared helpers                                                       #
# --------------------------------------------------------------------- #


def _a_structure_path(ctx, param, value):
    """A STRUCTURE'S OUTPUT, ASKED BEFORE ANY WORK: the codec's name rule
    (`StructureCodec.refused_name`: a ``.xyz``; a ``.pdb`` is read, never
    written), so a build, a lookup or a question is never spent on a name
    that is then refused.  ``-`` (stdout) and an option left out pass."""
    if value is None or str(value) == "-":
        return value
    from .workingcopy_structure import StructureCodec
    refused = StructureCodec.refused_name(value)
    if refused is not None:
        raise click.BadParameter(refused, ctx=ctx, param=param)
    return value


def _write_pair(struct: Structure, path) -> None:
    """THE PAIR IS THE FILE (`model/structure.md` § 2.4): ``struct`` written
    through the codec as a ``.xyz`` with its sidecar -- the builders',
    ``modify``'s and ``xv2xyz``'s output, each name asked before the work
    (:func:`_a_structure_path`) -- a refusal the codec still raises said as
    the command's error."""
    from .structure import title_folded_said
    from .workingcopy_structure import StructureCodec
    try:
        StructureCodec().write(struct, path)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    folded = title_folded_said(struct.title)
    if folded is not None:
        click.echo(f"note: {folded}", err=True)


def _emit(struct: Structure, *,
          out: Optional[str],
          pyscf_atom_block: bool) -> None:
    """Write the built Structure to whatever destinations the user asked
    for.  No destination at all -> dump XYZ to stdout (Unix-pipeable)."""
    # THE PAIR IS THE FILE here too (`model/structure.md` § 2.4): the codec
    # writes the geometry and its sidecar, which carries the pin and
    # whatever the builder set -- the DNA/RNA duplex builders' residue
    # identity among it.
    wrote_anything = False
    if out:
        _write_pair(struct, out)
        click.echo(f"wrote {struct.n_atoms} atoms to {out}", err=True)
        wrote_anything = True
    if pyscf_atom_block:
        click.echo(struct.to_pyscf(as_string=True))
        wrote_anything = True
    if not wrote_anything:
        sys.stdout.write(_struct_to_text(struct))
    click.echo(struct.summary(), err=True)


def _build(kind: str, sequence: str, **asked) -> Structure:
    """``kind`` built from ``sequence`` through the one build door
    (`builders.build`, as the build route builds), and what is said of what
    it built printed as every finding is (`validation.report`;
    `science/validation.md` § 4.1 R5): the build's own findings, and the
    structure's own (`validation.structure_findings`, what `molbuilder
    validate` says with no engine named -- atoms on top of each other among
    them)."""
    from .builders import build
    from .validation import report, structure_findings
    made = build(kind, sequence, **asked)
    report(made.findings + structure_findings(made.structure),
           raise_on_error=False)
    return made.structure


# --------------------------------------------------------------------- #
#  Top-level group                                                      #
# --------------------------------------------------------------------- #


# THE EDGE, the group's own (`cli_edge`): a file a command cannot read is
# said as a refusal, in its reader's words, whichever command met it.
@click.group(
    cls=GroupSayingFileRefusals,
    context_settings={"help_option_names": ["-h", "--help"]},
)
def cli() -> None:
    """Build a 3-D molecule from a sequence / SMILES / name and turn
    it into SIESTA / PySCF / ASE input."""


# `molbuilder envs ...`  (doctor / install / list).  Recipe registry +
# doctor + install live under molbuilder/envs/; the CLI surface is a
# self-contained click group registered here as a single sub-group.
cli.add_command(envs_group)

# `molbuilder jobset ...`  (engine-agnostic staged execution).  See
# molbuilder/jobset/ + docs/execution/job-system.md.
from .jobset._cli import describe_cmd, jobset_group
cli.add_command(jobset_group)
# `molbuilder describe` -- a calculation's description and its job request,
# written once; describing is not a job verb (docs/execution/job-request.md 9).
cli.add_command(describe_cmd)

# `molbuilder jobs ...`  (status / stop): the jobs launched from this
# machine, kept the way a server is (docs/execution/job-system.md 6.0a).
from .jobs_cli import jobs_group
cli.add_command(jobs_group)

# NO CALCULATION KIND HAS A VERB: there is no `spectra`, no `optimization`, no
# `vibration`.  A kind is described in `task.json` and run through `jobset` --
# decision 7, "everything is a job set", and a second way in is a second way to
# lose your results.


# `molbuilder pseudo ...`  (screen a pseudopotential set).
@click.group("pseudo",
             context_settings={"help_option_names": ["-h", "--help"]})
def pseudo_group() -> None:
    """Screen pseudopotential (.psml) sets before a run."""


@pseudo_group.command("check", short_help="screen a pseudopotential directory")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--elements", default=None,
              help="comma-separated species labels to require (e.g. "
                   "Au,C,H,S or Au1,Au2) -- SIESTA opens <label>.psml; "
                   "default: every species the directory's .psml files "
                   "are for.")
@click.option("--xc-functional", default=None,
              help="the calculation's XC functional -- flags pseudos "
                   "generated in another family; vdW-DF compares none.")
@click.option("--xc", "xc_authors", default=None,
              help="expected XC authors (e.g. PBE) -- flags pseudos of "
                   "other authors within the family --xc-functional names.")
@click.option("--relativistic", default="scalar", show_default=True,
              type=click.Choice(["scalar", "spin-orbit", "no"]),
              help="expected relativistic treatment.")
def cmd_pseudo_check(directory, elements, xc_functional, xc_authors,
                     relativistic):
    """Screen a directory of .psml files: coverage, XC + relativistic
    match, dead Kleinman-Bylander projectors (ekb=0, a defective
    pseudo), and generator-version consistency across the set.

    Exits non-zero on any ERROR-severity issue -- a missing or misnamed
    pseudo, a file SIESTA cannot open (the same ``ERROR_STATUSES`` the
    SIESTA preflight blocks on) -- so it can gate a workflow; what a file
    says of its physics is a warning.
    """
    from pathlib import Path as _P
    from molbuilder.pseudos import (labels_in_directory, check_coverage,
                                    ERROR_STATUSES)

    d = _P(directory)
    if elements:
        els = [e.strip() for e in elements.split(",") if e.strip()]
    else:
        els = labels_in_directory(d)
        if not els:
            raise click.ClickException(f"no parseable .psml files in {d}")

    # The family the calculation's functional asks (`pseudos.
    # expected_xc_family`).
    from .pseudos import expected_xc_family
    fam = expected_xc_family(xc_functional)

    entries = check_coverage(els, d, expected_xc_family=fam,
                             expected_xc_authors=xc_authors or None,
                             expected_relativistic=relativistic)
    n_err = n_warn = 0
    for e in entries:
        if e.status == "ok":
            tag = "OK   "
        elif e.status in ERROR_STATUSES:
            tag = "ERROR"; n_err += 1
        else:
            tag = "WARN "; n_warn += 1
        click.echo(f"  [{tag}] {e.element:<8} {e.message}")
    click.echo(f"\n{len(entries)} checks: {n_err} error(s), {n_warn} warning(s).")
    if n_err:
        raise SystemExit(1)


cli.add_command(pseudo_group)


# --------------------------------------------------------------------- #
#  Build subcommands (peptide / dna / rna / smiles / name)              #
# --------------------------------------------------------------------- #


def _build_options(kind: str):
    """Decorator factory: shared --out / --pyscf-atom-block / --title
    options across all builder subcommands; a nucleic ``kind`` adds backend /
    form / terminal / no-protonate-phosphates, its choices the registry's
    (`builders.backends`) -- whether a kind is nucleic the build table's
    (`builders.GENERATORS`)."""
    nucleic = GENERATORS[kind].nucleic
    def deco(f):
        # Order matters because click stacks decorators bottom-up; later
        # decorators land later in --help.  Apply common opts first
        # (so they appear at the top of --help).
        if nucleic:
            f = click.option("--no-protonate-phosphates", is_flag=True,
                             help="keep phosphates deprotonated (charge -1 each); "
                                  "default is to add Hs so molecule is neutral")(f)
            f = click.option("--terminal", default=None,
                             type=click.Choice(list(TERMINALS)),
                             help=f"terminal phosphate state (default: "
                                  f"{DEFAULT_TERMINAL})")(f)
            f = click.option("--form", default=None,
                             type=click.Choice(list(KIND_FORMS[kind])),
                             help=f"helix form (default: {DEFAULT_FORM[kind]})")(f)
            f = click.option("--backend", default="auto", show_default=True,
                             type=click.Choice(["auto", *list(BACKENDS)]),
                             help="builder backend (auto-order is "
                                  + " > ".join(BACKENDS) + ")")(f)
        f = click.option("--title", default=None, help="optional title")(f)
        f = click.option("--pyscf-atom-block", "--pyscf", "pyscf_atom_block",
                         is_flag=True,
                         help="print PySCF-format atom block to stdout")(f)
        f = click.option("--out", default=None, type=click.Path(),
                         callback=_a_structure_path,
                         help="write .xyz file to this path")(f)
        f = click.argument("sequence")(f)
        return f
    return deco


@cli.command("peptide", short_help="build a polypeptide from sequence")
@_build_options("peptide")
def cmd_peptide(sequence, out, pyscf_atom_block, title):
    """Build a polypeptide from a 1-letter sequence (with [SEP] etc)."""
    s = _build("peptide", sequence, title=title)
    _emit(s, out=out, pyscf_atom_block=pyscf_atom_block)


@cli.command("dna", short_help="build DNA: a strand or a duplex notation")
@_build_options("dna")
def cmd_dna(sequence, out, pyscf_atom_block, title,
            backend, form, terminal, no_protonate_phosphates):
    """Build DNA from a sequence: a single strand, or a duplex notation --
    ``ds,<seq>`` for the canonical duplex, ``strand1,strand2`` for an
    explicit one."""
    s = _build("dna", sequence, title=title, backend=backend, form=form,
               terminal=terminal,
               protonate_phosphates=not no_protonate_phosphates)
    _emit(s, out=out, pyscf_atom_block=pyscf_atom_block)


@cli.command("rna", short_help="build single-stranded RNA from a sequence")
@_build_options("rna")
def cmd_rna(sequence, out, pyscf_atom_block, title,
            backend, form, terminal, no_protonate_phosphates):
    """Build single-stranded RNA from a sequence."""
    s = _build("rna", sequence, title=title, backend=backend, form=form,
               terminal=terminal,
               protonate_phosphates=not no_protonate_phosphates)
    _emit(s, out=out, pyscf_atom_block=pyscf_atom_block)


@cli.command("smiles", short_help="build a molecule from SMILES (RDKit)")
@_build_options("smiles")
def cmd_smiles(sequence, out, pyscf_atom_block, title):
    """Build a molecule from a SMILES string (needs rdkit)."""
    s = _build("smiles", sequence, title=title)
    _emit(s, out=out, pyscf_atom_block=pyscf_atom_block)


@cli.command("name", short_help="build a molecule from common/IUPAC name (PubChem)")
@_build_options("name")
def cmd_name(sequence, out, pyscf_atom_block, title):
    """Build a molecule from a common or IUPAC name (needs pubchempy)."""
    s = _build("name", sequence, title=title)
    _emit(s, out=out, pyscf_atom_block=pyscf_atom_block)


# --------------------------------------------------------------------- #
#  validate subcommand (geometry + optional config preflight, JSON out) #
# --------------------------------------------------------------------- #


@cli.command("validate",
             short_help="run validation checks on a structure; print Issue JSON")
@click.argument("input_path", metavar="input")
@click.option("--engine", default=None,
              type=click.Choice(_engines()),
              help="run engine-specific config checks too (default: "
                   "the structure's own checks, its box's and its "
                   "geometry's)")
@click.option("--calculation", default=None,
              type=click.Choice(_kinds()),
              help="the kind of calculation the engine's checks are for -- "
                   "asked with --engine, since an engine's checks are "
                   "always a kind's too")
@click.option("--exit-on-error", is_flag=True,
              help="exit 2 when any error-severity Issue is found "
                   "(useful in CI / shell preflight loops)")
@click.option("--pretty", is_flag=True,
              help="indent the JSON output (default is one-issue-per-line "
                   "compact form, easier to grep in shell pipelines)")
def cmd_validate(input_path, engine, calculation, exit_on_error, pretty):
    """Run molbuilder's validation suite on a structure file.

    Reads an XYZ or PDB (or `-` for stdin), runs the structure's own
    checks -- its box's (a cell with no volume, or a periodic axis with no
    lattice, is an error) and its geometry's (min atom distance, h_ratio, polymer
    orientation, image distance, cell volume) -- plus optional
    engine-specific config checks, and emits the resulting Issue list as
    JSON to stdout.

    Exit code with --exit-on-error: 0 if no errors, 2 if any error.
    Without the flag: always 0 (warnings don't stop the run).

    Pipeline-friendly:

        molbuilder dna ATGC | molbuilder validate -

        molbuilder validate run.xyz --engine siesta \\
            --calculation optimization --exit-on-error \\
            && molbuilder describe --structure P/structure/run.xyz --bundle P/optimization/calc --engine siesta --calculation optimization
    """
    from .validation import structure_findings, validate

    with _resolve_input_path(input_path) as resolved:
        struct, _cell, _said = _struct_for_validate(resolved)

    if (engine is None) != (calculation is None):
        raise click.UsageError(
            "--engine and --calculation go together: an engine's checks are "
            "a kind's too, and the structure's own checks take neither")
    if engine:
        # A KIND THE ENGINE DOES NOT RUN is refused as the flags are, by the
        # kind table's one door, which names the engines it runs on.
        from .kind_table import KindTableError, kind as _kind
        try:
            _kind(calculation).on(engine)
        except KindTableError as exc:
            raise click.UsageError(str(exc)) from exc
        # THE ENGINE'S CONFIG CHECKS on the config a description of this
        # kind starts from, nothing stated (`template.stated_config`): every
        # value at the one default (`template.default_of`) -- a vibration's
        # relaxation at the tight
        # tolerance the kind recommends, never the class's general one --
        # the file's box handed over where the engine computes in the
        # structure's cell (the engine table's ``computes_in``); one
        # computing in free space is judged on the structure's own.
        from .engine_table import config_class, engine as _engine
        from .template import stated_config
        cfg, _ = stated_config(config_class(engine), calculation)
        issues = validate(struct, cfg,
                          calculation=calculation,
                          cell=(_cell if _engine(engine).computes_in == "cell"
                                else None))
    else:
        # NO ENGINE: the structure's own findings, its box's included -- a
        # box that is no box is an error whatever runs on it
        # (`science/validation.md` § 4.1).
        issues = structure_findings(struct, cell=_cell)

    payload = {
        "input": input_path,
        "engine": engine,
        "calculation": calculation,
        "n_issues": len(issues),
        "n_errors": sum(1 for i in issues if i.severity == "error"),
        "n_warnings": sum(1 for i in issues if i.severity == "warn"),
        "issues": [
            i.to_json()
            for i in issues
        ],
    }
    if pretty:
        click.echo(json.dumps(payload, indent=2))
    else:
        click.echo(json.dumps(payload))

    if exit_on_error and payload["n_errors"] > 0:
        sys.exit(2)


def _agree_to_atom_indices(struct, indices, *, auto_yes: bool,
                           check_range: bool = True,
                           restored: bool = False) -> None:
    """THE CLI'S ATOM INDICES, AGREED (`model/overview.md` § 2; user,
    2026-10-10: *"we will give notification to user to agree that indices
    start from 0 and could be different from atom list in the UI"*): what a
    person typed is the code's own index, counted from 0 and never
    reinterpreted, while the UI's atom list numbers the same atoms from 1 --
    so the command says so, names the atoms, and asks before it acts
    (`jobset.ask.confirm`, on stderr: stdout may be the structure; ``--yes``
    for a script or a pipe, which has no one to ask).  An index outside the
    structure is refused first -- unless ``check_range`` is off, for
    `--electrode`, whose later slabs may centre on atoms an earlier one adds
    and are checked against the grown structure, slab by slab.  ``restored``:
    the file was in an engine's order and is edited in the user order, so the
    indices count in the user order, not the file's (`model/overview.md` § 2.2a)."""
    from .jobset.ask import confirm
    if check_range:
        # THE ONE BOUNDS CHECK (`atom_permutation.checked_indices`), said as
        # this option's refusal.
        from .atom_permutation import AtomIndexError, checked_indices
        try:
            checked_indices(indices, struct.n_atoms)
        except AtomIndexError as exc:
            raise click.BadParameter(str(exc)) from None
    said = confirm(
        "Atom indices count from 0 here, as in code -- the UI's atom list "
        "numbers the same atoms from 1, so atom index 0 is #1 there.\n"
        + ("  They count in the user order, not the file's -- as the "
           "Molbuilder tab numbers them; the Results tab shows this file in "
           "its own order.\n" if restored else "")
        + f"  This call names "
        f"{struct.atoms_named(sorted({int(i) for i in indices}))}.",
        auto_yes=auto_yes, question="act on these atoms?", err=True)
    if not said.asked:
        raise click.ClickException(
            "no terminal to agree that these atom indices count from 0 -- "
            "pass --yes to agree; nothing written")
    if not said:
        raise click.ClickException("not agreed -- nothing written")


def _struct_for_validate(path, *, editing: bool = False):
    """Read either XYZ or PDB through the codec; return ``(Structure,
    optional cell array, what the read said)`` -- its notices
    (`workingcopy_structure._READ_NOTICES`), each printed on stderr.

    FRAME 0 OF A FRAME SET, SAID (``model/structure.md`` § 2.3, *Which
    frame*): the CLI's commands work on one structure, and a door that prints
    says when it took one frame of several -- a line, never a refusal.
    ``editing`` is the editing command's read: a file of several frames is
    REFUSED (§ 2.3: an edit acts on one structure, and the command line has
    no one to ask which), and the file is read IN THE USER ORDER
    (`model/overview.md` § 2.2a, I8) -- one in an engine's order put back,
    said, one of a run whose order nothing states refused (I9), which a
    reading command opens, said.  A deck block of its run that cannot be
    read is refused, naming it.
    """
    import numpy as np
    from .deck_record import DeckRecordUnreadable
    from .runs import OrderUnstated
    from .workingcopy_structure import ORDER_UNSTATED, StructureCodec
    said: list = []
    try:
        whole = StructureCodec().load(
            path, frames=True, said_out=said,
            opened=() if editing else (ORDER_UNSTATED,),
            in_user_order=editing)
    except (DeckRecordUnreadable, OrderUnstated) as exc:
        raise click.ClickException(str(exc)) from exc
    for notice in said:                # what the read says (structure.md § 2.3)
        click.echo(notice.message, err=True)
    if whole.n_frames > 1 and editing:
        raise click.ClickException(
            f"{Path(path).name} holds {whole.n_frames} frames -- molbuilder "
            f"modify edits one structure, and a frame set is not edited"
            f": take the frame you mean out first, "
            f"with a script (StructureCodec().load(path, frame=i)) or in the "
            f"Modify tab, which asks which")
    if whole.n_frames > 1:
        from .structure import frame_words
        click.echo(f"{Path(path).name} holds {whole.n_frames} frames; "
                   f"{frame_words(0, whole.n_frames)} was taken", err=True)
    struct = StructureCodec.frame_choice(whole)
    return struct, (np.asarray(struct.cell, dtype=float)
                    if struct.cell is not None else None), said


# --------------------------------------------------------------------- #
#  modify subcommand (XYZ/PDB structure editor; nanojunction builder)   #
# --------------------------------------------------------------------- #


def _parse_index_csv(values, flag):
    """``--delete 12,13 --delete 7`` -> ``[12, 13, 7]``.  Flag is the
    name used in error messages."""
    out: list = []
    for v in values or ():
        for tok in v.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                out.append(int(tok))
            except ValueError:
                raise click.BadParameter(
                    f"{flag} expects comma-separated integers; "
                    f"got {tok!r}"
                )
    return out


def _parse_xy_csv(value, flag):
    """``"0.5,-0.3"`` -> ``(0.5, -0.3)``."""
    parts = value.split(",")
    if len(parts) != 2:
        raise click.BadParameter(
            f"{flag} expects 'dx,dy' (two floats, comma-separated); got {value!r}"
        )
    try:
        return float(parts[0].strip()), float(parts[1].strip())
    except ValueError:
        raise click.BadParameter(
            f"{flag} entries must be floats; got {value!r}"
        )


def _parse_two_ints_csv(value, flag):
    """``"3,5"`` -> ``(3, 5)``."""
    parts = value.split(",")
    if len(parts) != 2:
        raise click.BadParameter(
            f"{flag} expects two comma-separated integers; got {value!r}"
        )
    try:
        return int(parts[0].strip()), int(parts[1].strip())
    except ValueError:
        raise click.BadParameter(
            f"{flag} entries must be integers; got {value!r}"
        )


def _parse_ints_csv(value, flag):
    """``"3,0,7"`` -> ``[3, 0, 7]`` (one or more integers).  Used for the
    electrode centre-index list (the atoms whose centroid the slab centres
    on).  Rejects an empty list -- callers who want origin-centring omit the
    field entirely at the API level."""
    parts = [p.strip() for p in value.split(",") if p.strip() != ""]
    if not parts:
        raise click.BadParameter(
            f"{flag} expects one or more comma-separated atom indices; "
            f"got {value!r}"
        )
    try:
        return [int(p) for p in parts]
    except ValueError:
        raise click.BadParameter(
            f"{flag} entries must be integers; got {value!r}"
        )


def _parse_size3(size_str, flag):
    """``"3x3x2"`` -> ``(3, 3, 2)``.  Tolerates whitespace around the
    individual integer fields."""
    parts = size_str.split("x")
    if len(parts) != 3:
        raise click.BadParameter(
            f"{flag}: size {size_str!r} must be 'MxNxL' (three integers separated by 'x')"
        )
    try:
        return tuple(int(p.strip()) for p in parts)
    except ValueError:
        raise click.BadParameter(
            f"{flag}: size {size_str!r} components must be integers"
        )


#: WHICH WALK CONTINUES THE CRYSTAL, per side.  `add_slab`'s `sequence` is
#: read along the growth direction, so "the crystal carries on outward from
#: the contact" is the forward walk going up and the backward walk going down.
#: Written once here because both electrodes of a junction want it and a
#: mapping retyped per call site is a mapping that eventually disagrees.
#: The stacking walk, read ALONG the growth direction: growing `+z` the
#: sequence runs forward, growing `-z` it runs backward, so both slabs are
#: slices of the same crystal rather than one being reversed.
#:
#: IT IS THE WALK, NOT THE SEAM.  `junction-cell.md` § 3.2 records the
#: measurement: `sequence` alone does not change the registry at the
#: boundary, so with both slabs left on registry 0 every layer count the
#: table calls *continues* comes out eclipsed on (100)/(110) and twinned on
#: (111).  What decides the seam is `start_registry`, a spec field.
#: `add_slab`'s own words, in the order it lists them: the forward walk on
#: the slab growing up, the backward walk on the one growing down.
_WALK_ALONG_GROWTH = dict(zip(_SLAB_GROWS, _SLAB_SEQUENCES))


#: Registry spellings the spec accepts.  Letters are what the surface's own
#: stacking is called (`junction-cell.md` § 2), indices are what `add_slab`
#: takes; both reach the same parameter, and it is taken modulo the plane's
#: period there, so `C` on a two-period surface is A rather than an error.
_REGISTRY_LETTERS = {"a": 0, "b": 1, "c": 2}


def _parse_registry(raw: str, spec: str) -> int:
    """`A`/`B`/`C` or a non-negative index -> the `start_registry` int."""
    got = _REGISTRY_LETTERS.get(raw.lower())
    if got is not None:
        return got
    try:
        val = int(raw)
    except ValueError:
        raise click.BadParameter(
            f"--electrode {spec!r}: registry {raw!r} must be A, B or C "
            f"(the stacking layer this slab starts on), or an index 0, 1, 2")
    if val < 0:
        raise click.BadParameter(
            f"--electrode {spec!r}: registry index {val} must not be negative")
    return val


def _parse_electrode_spec(spec):
    """Parse one ``--electrode`` value into a kwargs dict.

**One slab per flag**: ``ELEM:PLANE:MxNxL@contact=DIST:+z=I,J,...``
    or ``...:-z=I,J,...``.  ``DIST`` is the centre-to-closest-layer distance
    for the chosen side, and the slab centres on the CENTROID of the trailing
    index list (1 index -> that atom, 2 -> their midpoint, N -> centroid).
    A junction is two flags, one per side, each saying where its slab goes.

    Returns a dict whose ``"mode"`` is always ``"single"`` -- one slab per
    flag, with its own side and stand-off.
    """
    main, sep, after_at = spec.partition("@")
    if not sep or not after_at:
        raise click.BadParameter(
            f"--electrode {spec!r}: missing '@contact=...' "
            f"section.  See `{as_typed('modify', '--help')}` for the "
            f"format."
        )
    # Strip whitespace on every parsed field so e.g. ``+z = 3`` (with
    # spaces) and ``Au : 111 : 3x3x2`` are accepted gracefully.
    main_parts = [p.strip() for p in main.split(":")]
    if len(main_parts) != 3:
        raise click.BadParameter(
            f"--electrode {spec!r}: expected ELEM:PLANE:MxNxL before '@'; "
            f"got {main_parts!r}"
        )
    element, plane, size_str = main_parts
    size = _parse_size3(size_str, f"--electrode {spec!r}")

    # The @-section is "key=val:rest".  Split on the first colon.
    keyval, has_colon, rest = after_at.partition(":")
    if not has_colon or not rest:
        raise click.BadParameter(
            f"--electrode {spec!r}: missing trailing centre-index section "
            f"after '@{keyval}:'."
        )
    key, has_eq, val = keyval.partition("=")
    key = key.strip().lower()                   # R3: case-insensitive
    val = val.strip()
    rest = rest.strip()
    if not has_eq:
        raise click.BadParameter(
            f"--electrode {spec!r}: '@{keyval}' must be "
            f"'@contact=NUM' (key=value form)"
        )
    if key == "gap":
        # `gap` -- the electrode-to-electrode distance of a PAIR, meaningless
        # for one slab -- is refused by name rather than falling into the
        # generic "unknown key", which would read as a typo: the message says
        # what to do instead.
        raise click.BadParameter(
            f"--electrode {spec!r}: '@gap=' is not an electrode field -- a "
            f"pair is two electrodes.  Pass --electrode twice, one per side, "
            f"each with '@contact=NUM:+z=I' or ':-z=I'.")
    try:
        distance = float(val)
    except ValueError:
        raise click.BadParameter(
            f"--electrode {spec!r}: distance {val!r} after '@{key}=' must be a float"
        )

    if key == "contact":
        # OPTIONAL `registry=` BETWEEN THE STAND-OFF AND THE SIDE.
        #
        # Which stacking layer this slab starts on -- A, B or C on fcc(111),
        # A or B on (100)/(110), taken modulo the surface's own period by
        # `add_slab`.  It is the control that decides whether the seam
        # continues the crystal (`junction-cell.md` § 3.1, and the
        # MEASURED FALSE note at § 3.2): the two sides of a junction want
        # DIFFERENT registries, which is why this is per-flag and not one of
        # the uniform `--electrode-*` options.  Omitted means 0.
        start_registry = 0
        head, sep2, tail = rest.partition(":")
        hkey, has_eq3, hval = head.partition("=")
        if has_eq3 and hkey.strip().lower() == "registry":
            if not sep2 or not tail.strip():
                raise click.BadParameter(
                    f"--electrode {spec!r}: '@...:registry=' must be "
                    f"followed by the side, as ':+z=I,J' or ':-z=I,J'")
            start_registry = _parse_registry(hval.strip(), spec)
            rest = tail.strip()
        # Single mode: trailing field is "+z=I,J,..." or "-z=I,J,..."
        side, has_eq2, idx_str = rest.partition("=")
        side = side.strip()
        idx_str = idx_str.strip()
        if not has_eq2 or side not in _SLAB_GROWS:
            raise click.BadParameter(
                f"--electrode {spec!r}: '@contact=' (single mode) requires "
                f"the trailing field to be '+z=I,J,...' or '-z=I,J,...'; "
                f"got {rest!r}"
            )
        # ORDER IS PART OF THE GRAMMAR, so say so rather than letting the
        # misplaced key arrive as a bad integer.  `registry=` is recognised
        # only between `contact=` and the side; written after the side it
        # lands inside the centre-index list, where the integer refusal would
        # be true and no help at all.
        if "registry=" in idx_str.lower():
            raise click.BadParameter(
                f"--electrode {spec!r}: 'registry=' comes BEFORE the side, "
                f"as '@contact=NUM:registry=A:+z=I' -- written after it, it "
                f"is read as part of the centre-index list")
        center_indices = _parse_ints_csv(idx_str, f"--electrode {spec!r}")
        return {
            "mode": "single",
            "element": element, "plane": plane, "size": size,
            "contact_distance": distance,
            "side": side, "center_indices": center_indices,
            "start_registry": start_registry,
        }
    raise click.BadParameter(
        f"--electrode {spec!r}: unknown key {key!r}; expected 'contact'"
    )


def _struct_to_text(struct):
    """A Structure as XYZ text, for stdout (output_path == '-'): molbuilder
    writes XYZ alone, a ``.pdb`` read, never written (`model/structure.md`
    § 2.4).

    A TEXT ALONE HOLDS AN ELEMENT PER ATOM (`model/chemistry.md` § 3): a
    species label that is not its element (``Au1``) has no room in it, so
    that is said, never dropped without a word -- a pair written to a file
    keeps the labels in its sidecar."""
    labels = struct.labelled_species()
    if labels:
        click.echo(f"note: the species labels {', '.join(labels)} are "
                   f"written as their elements: an XYZ text alone has no "
                   f"room for them.  Write the structure to a file instead "
                   f"to keep them in its .molstruct.json.", err=True)
    return struct.to_xyz()


@cli.command("modify",
             short_help="edit a structure: one operation per call "
                        "(delete / orient / rotate / electrode)")
@click.argument("input_path",  metavar="input")
@click.argument("output_path", metavar="output", callback=_a_structure_path)
# Operation flags -- exactly one TYPE must be present per call (delete,
# orient, rotate, or electrode).  Multiple instances of the same TYPE
# are allowed where geometrically meaningful (delete: flatten;
# electrode: apply each in order).
@click.option("--delete", multiple=True, metavar="INDICES",
              help="comma-separated atom indices to delete -- counted from "
                   "0, as in code (the UI's atom list numbers atoms from 1); "
                   "may be repeated, all entries flattened into one pass")
@click.option("--orient-axis", default=None, metavar="A0,A1",
              help="rotate so the vector from atom index A0 to atom index A1 "
                   "-- counted from 0, as in code -- forms --angle (degrees, "
                   "default 0) with --axis")
@click.option("--rotate", multiple=True, metavar="AXIS:ANGLE",
              help="rotate every atom around AXIS (x/y/z) by ANGLE "
                   "degrees, e.g. 'z:90'.  Single-instance per call: "
                   "passing --rotate twice is rejected.")
@click.option("--electrode", multiple=True,
              metavar="ELEM:PLANE:MxNxL@KEY=VAL:CENTER_INDICES",
              help="add ONE FCC slab, centred on the CENTROID of the "
                   "trailing atom-index list, counted from 0 (1 index -> "
                   "that atom, 2 -> their midpoint, N -> centroid).  "
                   "'Au:111:3x3x2@contact=2.4:+z=3' -- contact is the "
                   "centre-to-closest-layer distance for that side.  Repeat "
                   "the flag for the other side, or for stepped contacts.  "
                   "Optional ':registry=A|B|C' after contact picks the "
                   "stacking layer this slab starts on; the two sides of a "
                   "junction need DIFFERENT registries for the seam to "
                   "continue the crystal (default A on both, as before).")
# Sub-options for --orient-axis
@click.option("--axis", default=_ORIENT_DEFAULTS["axis"], show_default=True,
              type=click.Choice(list(_AXES)),
              help="target axis for --orient-axis")
@click.option("--angle", type=float, default=_ORIENT_DEFAULTS["angle"],
              show_default=True,
              help="tilt angle (degrees) between anchor pair vector and "
                   "--axis after orient.  Default 0 = exactly aligned. "
                   "Tilt happens in xz-plane for --axis z, xy-plane for "
                   "--axis x, yz-plane for --axis y.")
@click.option("--center", default=_ORIENT_DEFAULTS["center"],
              show_default=True,
              type=click.Choice(list(_ORIENT_CENTERS)),
              help="how to translate the structure after rotation")
# Sub-options for --electrode (apply uniformly to every --electrode in
# the call; for asymmetric cases, use multiple `molbuilder modify`
# invocations through a stdin/stdout pipe)
@click.option("--orthogonal", is_flag=True,
              help="use ASE's orthogonal supercell (only meaningful for "
                   "fcc(111))")
@click.option("--electrode-offset", default="0,0", metavar="DX,DY",
              show_default=True,
              help="lateral (Δx, Δy) shift in Å applied to every "
                   "--electrode slab in this call")
@click.option("--lattice-constant", type=float, default=None,
              help="override the lattice constant (Å) for every "
                   "--electrode in this call; default uses the value "
                   "from molbuilder/data/fcc_lattice.json")
# Universal
@click.option("--yes", "auto_yes", is_flag=True,
              help="agree, without being asked, that the atom indices given "
                   "count from 0 -- for a script or a pipe, which has no one "
                   "to ask")
def cmd_modify(input_path, output_path,
               delete, orient_axis, rotate, electrode,
               axis, angle, center,
               orthogonal, electrode_offset, lattice_constant,
               auto_yes):
    """Edit a structure: one operation TYPE per CLI call.  The operation
    types are mutually exclusive; chain calls via stdin/stdout pipes
    (`-` for input or output) for multi-step workflows.

    Operation types:

      --delete INDICES         drop atoms (multi-instance: flatten)
      --orient-axis A0,A1      rotate anchor pair onto --axis
      --rotate AXIS:ANGLE      spin every atom around AXIS
      --electrode SPEC         add an FCC electrode (multi-instance allowed)

    Examples -- canonical Au-bdt-Au junction in a 3-step pipe.  One slab
    per flag: each says which side it goes on and how far it stands off.

        # input: relaxed BDT geometry with 4 atoms (S-C-C-S); the atom
        # indices count from 0, and --yes agrees to it in a pipe
        molbuilder modify bdt.xyz - --orient-axis 0,3 --center midpoint --yes |
          molbuilder modify - junction.xyz --yes \\
              --electrode Au:111:3x3x2@contact=2.4:registry=B:+z=3 \\
              --electrode Au:111:3x3x2@contact=2.4:registry=A:-z=0

        # the two registries differ on purpose: with both slabs on the same
        # one the boundary twins instead of continuing the crystal
        #.  Omit `registry=` and both stay on A.

    Stepped 3×3 + 4×4 contact on the same side:

        molbuilder modify oriented.xyz junction.xyz \\
            --electrode Au:111:3x3x1@contact=2.4:+z=3 \\
            --electrode Au:111:4x4x1@contact=2.4:+z=3

    Asymmetric junction (Au top, Cu bottom):

        molbuilder modify oriented.xyz step1.xyz \\
            --electrode Au:111:3x3x2@contact=2.4:+z=3
        molbuilder modify step1.xyz junction.xyz \\
            --electrode Cu:111:3x3x2@contact=2.0:-z=0

    ASE's own error message bubbles up if the
    requested (m, n) doesn't satisfy the chosen cell shape.
    """
    import numpy as np

    from .modify import (
        add_slab,
        delete_atoms, orient_along_axis, rotate_around_axis,
    )

    # Reject duplicate --rotate (single-instance flag despite multiple=True
    # which is only used to detect repeats).
    if len(rotate) > 1:
        raise click.UsageError(
            f"--rotate is single-instance per call; got {len(rotate)} "
            f"values: {list(rotate)!r}.  Apply rotations one at a time "
            f"and chain via stdin/stdout pipes."
        )
    rotate_value = rotate[0] if rotate else None

    # Operation-type mutex: exactly one of the four types per call.
    op_types = {
        "--delete":      bool(delete),
        "--orient-axis": orient_axis is not None,
        "--rotate":      rotate_value is not None,
        "--electrode":   bool(electrode),
    }
    given = [k for k, v in op_types.items() if v]
    if not given:
        raise click.UsageError(
            "exactly one of --delete, --orient-axis, --rotate, --electrode "
            f"is required.  Run separate `{as_typed('modify')}` invocations "
            "for multiple operation types (use '-' for stdin/stdout to chain)."
        )
    if len(given) > 1:
        raise click.UsageError(
            f"only one operation TYPE per call; got {given!r}.  "
            f"Within --delete and --electrode multiple instances are fine; "
            f"mixing TYPES requires separate calls (use '-' to chain)."
        )

    # Sub-option warnings: catch "ignored sub-option" cases up front so the
    # user notices before they expect them to take effect.
    # THE VALUE, NOT ITS NAME: a warning keyed on the SPELLING of the
    # signature (`locals()[name]`) would take the whole command down on a
    # parameter rename.
    _ORIENT_NONDEFAULTS = tuple(
        (name, value, _ORIENT_DEFAULTS[name])
        for name, value in (("axis", axis), ("angle", angle),
                            ("center", center)))
    if not op_types["--orient-axis"]:
        for name, value, default in _ORIENT_NONDEFAULTS:
            if value != default:
                click.echo(
                    f"warning: --{name} is a sub-option of --orient-axis; "
                    f"value {value!r} is ignored without --orient-axis.",
                    err=True,
                )
    _ELECTRODE_NONDEFAULTS = (
        ("orthogonal",        orthogonal,        False),
        ("electrode-offset",  electrode_offset,  "0,0"),
        ("lattice-constant",  lattice_constant,  None),
    )
    if not op_types["--electrode"]:
        for name, value, default in _ELECTRODE_NONDEFAULTS:
            if value != default:
                click.echo(
                    f"warning: --{name} is a sub-option of --electrode; "
                    f"value {value!r} is ignored without --electrode.",
                    err=True,
                )

    with _resolve_input_path(input_path) as resolved:
        struct, _cell, said = _struct_for_validate(resolved, editing=True)
    n_in = struct.n_atoms
    # AN EDITOR HOLDS ONLY THE USER ORDER (`model/overview.md` § 2.2a, I8): the
    # read opened a file in an engine's order restored, and said so.
    from .workingcopy_structure import RESTORED
    restored = any(s.where == RESTORED for s in said)

    # THE ATOM INDICES TYPED, read once and agreed before anything acts.
    typed: list = []
    if op_types["--delete"]:
        indices = _parse_index_csv(delete, "--delete")
        typed = list(indices)
    elif op_types["--orient-axis"]:
        anchors = _parse_two_ints_csv(orient_axis, "--orient-axis")
        typed = list(anchors)
    elif op_types["--electrode"]:
        specs = [_parse_electrode_spec(s) for s in electrode]
        typed = [i for spec in specs for i in spec["center_indices"] or ()]
    if typed:
        _agree_to_atom_indices(struct, typed, auto_yes=auto_yes,
                               check_range=not op_types["--electrode"],
                               restored=restored)

    try:
        if op_types["--delete"]:
            struct = delete_atoms(struct, indices)

        elif op_types["--orient-axis"]:
            struct = orient_along_axis(struct, anchors, axis=axis,
                                        angle=angle, center=center)

        elif op_types["--rotate"]:
            ax, _sep, ang_str = rotate_value.partition(":")
            ax = ax.strip()
            ang_str = ang_str.strip()
            if not _sep or ax not in _AXES:
                raise click.BadParameter(
                    f"--rotate must be 'AXIS:ANGLE' with AXIS in "
                    f"{'/'.join(_AXES)}; got {rotate_value!r}"
                )
            try:
                ang = float(ang_str)
            except ValueError:
                raise click.BadParameter(
                    f"--rotate angle {ang_str!r} must be a float"
                )
            struct = rotate_around_axis(struct, axis=ax, angle=ang)

        else:  # electrode
            # THE FLAG IS THE CONVENIENCE; `add_slab` IS THE BUILDER.
            #
            # `--electrode` says "put a slab this far from these atoms, on
            # this side" -- a genuinely useful way to ask.  The arithmetic
            # happens HERE, where the convenience lives, and the placement
            # goes to the one builder: centroid -> an absolute `start_z`,
            # side -> `grow`, and the anchor's xy folded into the absolute
            # `offset`.  The crystal CARRIES ON outward from the contact
            # instead of reflecting, so `-z` does not flip the layer order.
            # In the walk vocabulary (`sequence`) that is a different value
            # per side -- read along the growth
            # direction, going up from a layer is the forward walk and going
            # down from one is the backward walk -- which is the mapping
            # `_WALK_ALONG_GROWTH` above writes down once.  Which LAYER each
            # slab starts that walk on is `registry=` in the spec, because
            # the walk alone does not decide the seam (§ 3.2).
            offset_xy = _parse_xy_csv(electrode_offset, "--electrode-offset")
            for spec_str, spec in zip(electrode, specs):
                idx = spec["center_indices"]
                if idx:
                    from .atom_permutation import (AtomIndexError,
                                                   checked_indices)
                    try:
                        checked_indices(idx, struct.n_atoms,
                                        what=f"--electrode {spec_str!r}: "
                                             f"centre atom index")
                    except AtomIndexError as exc:
                        raise click.BadParameter(str(exc)) from None
                    anchor = np.asarray(
                        struct.positions, dtype=float)[idx].mean(axis=0)
                else:
                    anchor = np.zeros(3, dtype=float)
                sign = 1.0 if spec["side"] == _SLAB_GROWS[0] else -1.0
                struct = add_slab(
                    struct,
                    element=spec["element"],
                    plane=spec["plane"],
                    size=spec["size"],
                    start_z=float(anchor[2]
                                  + sign * spec["contact_distance"]),
                    grow=spec["side"],
                    sequence=_WALK_ALONG_GROWTH[spec["side"]],
                    start_registry=spec["start_registry"],
                    orthogonal=orthogonal,
                    offset=(float(anchor[0]) + offset_xy[0],
                            float(anchor[1]) + offset_xy[1]),
                    lattice_constant=lattice_constant,
                )
    except (ValueError, IndexError) as exc:
        raise click.ClickException(str(exc)) from exc

    if str(output_path) == "-":
        click.echo(_struct_to_text(struct), nl=False)
    else:
        # THE PAIR IS THE FILE: a device's labels, held atoms and explicit
        # cell travel in the sidecar.
        _write_pair(struct, output_path)
        click.echo(
            f"Wrote {output_path}: {struct.n_atoms} atoms (input had {n_in})",
            err=True,
        )


@cli.command("xv2xyz",
             short_help=f"translate a SIESTA {SIESTA_XV} into a structure "
                        f"pair")
@click.argument("xv_path", metavar=f"input{SIESTA_XV}",
                type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("xyz_path", metavar="output.xyz", type=click.Path(path_type=Path),
                callback=_a_structure_path)
@click.option("--from-run", "from_run", is_flag=True, default=False,
              help=f"Take what the run that wrote input{SIESTA_XV} declared "
                   f"about its atoms -- its own deck's labels, held atoms and "
                   f"axis kinds -- and what it says about itself, its "
                   f"info.calculation and info.relaxation (a pair a "
                   f"transport calculation can cite).  Refused for a "
                   f"{SIESTA_XV} no run of ours holds.")
def cmd_xv2xyz(xv_path: Path, xyz_path: Path, from_run: bool) -> int:
    """Convert a SIESTA ``.XV`` final-coordinates file to a structure pair.

    THE PAIR IS THE FILE: what reopens it
    reads the pair.

    TWO MODES, and the difference is whether a metadata source is there.

    A ``.XV`` states the geometry and the lattice and nothing else.  On its
    own, everything it does not state is written at ITS DEFAULT -- and the
    default is `Structure`'s, applied by `Structure`, not restated here.  A
    stated lattice means periodic axes; no regions, no held atoms, no
    isolation padding.

    ``--from-run`` says the ``.XV`` is a run of ours: what that run declared
    about its atoms -- the labels, the held atoms, the axis kinds -- is
    taken from its own deck, through the run door, and what it says about
    itself -- ``info.calculation``, ``info.relaxation`` -- from the one
    composer the Results tab asks (:func:`_apply_run_metadata`).

    A FLAG, NOT A SNIFF: picking metadata out of a directory because it
    looked like a run is hard to notice when it is wrong.
    """
    from .parse.coords.siesta_xv import SiestaXVError, read_xv_with_cell

    try:
        struct, _cell = read_xv_with_cell(xv_path)
    except SiestaXVError as exc:
        raise click.ClickException(str(exc)) from exc

    note = (f"defaults (a bare {SIESTA_XV} states only the geometry and the "
            f"lattice)")
    if from_run:
        struct, note, restored = _apply_run_metadata(struct, xv_path)
        if restored:
            click.echo(restored)
    else:
        _refuse_a_reordered_run(xv_path)

    _write_pair(struct, xyz_path)
    click.echo(f"Wrote the pair at {xyz_path}: {struct.n_atoms} atoms, "
               f"cell preserved")
    click.echo(f"  metadata: {note}")
    return 0


def _its_run(path):
    """``(run, declared)`` -- the run of ours that holds ``path``
    (`runs.run_of`) and what it declared (`runs.declared`: its labels, its
    order record, that its deck predates the record) -- or ``None`` for a
    file no run of ours holds.  A deck block that cannot be read is refused,
    naming the deck.  THE ONE LOOKUP every CLI door asks that reads a run's
    file as it stands -- the bare readers, a bare ``xv2xyz``; one that
    builds from the run asks its view (``--from-run``)."""
    from .deck_record import DeckRecordUnreadable
    from .runs import declared, run_of
    run = run_of(Path(path))
    if run is None:
        return None
    try:
        return run, declared(run)
    except DeckRecordUnreadable as exc:
        raise click.ClickException(str(exc)) from exc


def _file_atoms(path, traj) -> Optional[dict]:
    """THE ATOM INDEX MAP a bare reader states of a file it read
    (:func:`atom_index.of_reading`), as its block."""
    from .atom_index import of_reading
    from .atom_permutation import AtomIndexError
    try:
        return of_reading(None if str(path) == "-" else path, traj).to_dict()
    except AtomIndexError as exc:
        raise click.ClickException(str(exc))


def _say_a_file_is_not_its_run(path):
    """A BARE FILE READER reads a file, not a run (`model/parse.md` § 5.3):
    of a run of ours in its engine's order it says so, on stderr -- the
    atoms it prints, and every atom index, are in that order -- and of a
    run whose deck predates the record, that nothing states its order
    (I9).  Returns what it found (:func:`_its_run`), for a verb that
    names its output by the run."""
    if str(path) == "-":
        return None
    found = _its_run(path)
    if found is None:
        return None
    said = found[1]
    if said.atom_order is not None:
        click.echo(
            f"note: {Path(path).name} is {said.atom_order.said} -- this reads "
            f"the file as the engine wrote it, and the atom indices in it "
            f"count in that order; the Results tab shows the run marked so, "
            f"and `{as_typed('xv2xyz', '--from-run')}` writes it in the "
            f"user order",
            err=True)
    elif said.order_unstated:
        click.echo(f"note: {said.order_unstated}", err=True)
    return found


def _refuse_a_reordered_run(xv_path: Path) -> None:
    """A bare ``xv2xyz`` of an ``.XV`` a reordered run of ours holds is
    refused, naming ``--from-run`` (`model/overview.md` § 2.2a): its atoms
    are in its engine's order, which only the run's deck states, and a pair
    written from them alone would be in that order, with nothing to say so.
    So is one whose run's deck predates the record (I9)."""
    from .runs import OrderUnstated
    found = _its_run(xv_path)
    if found is None:
        return
    said = found[1]
    try:
        said.require_order()
    except OrderUnstated as exc:
        raise click.ClickException(str(exc)) from exc
    order = said.atom_order
    if order is not None:
        raise click.ClickException(
            f"{xv_path.name} is {order.said}, as its run's deck states.  "
            f"Convert it with --from-run, which takes the run's labels and "
            f"puts the atoms back in the user order.")


def _apply_run_metadata(struct, xv_path: Path):
    """``--from-run``: ``(struct, note, said)`` -- ``struct`` with what the run
    that wrote ``xv_path`` declared about its atoms and what it says about
    itself, put back in the user order (`RunView.in_user_order`; a pair is
    written in the user order, `model/overview.md` § 2.2a, I1), one line saying
    where it came from, and the sentence of the restore (``None`` for a run
    in the user order).

    THE RUN'S VIEW, THE ONE EVERY DOOR THAT BUILDS A STRUCTURE FROM A RUN
    ASKS (`runs.view_of`, `model/parse.md` § 5.3, § 5b; plan B12, D19): the
    run that holds the ``.XV`` (`runs.run_of`), what its deck declared --
    labels, held atoms, axis kinds -- and what it says about itself, its
    ``info.calculation`` and ``info.relaxation`` (its own output,
    `Run.stdout`), so the pair saved here is the one a Results export saves.
    Nothing is looked for beside the ``.XV`` by its name.

    THE ``.XV``'s CELL AND THE ENGINE'S ORIGIN: these coordinates are the
    engine's own, so the cell is the one the run ended on and the offset a
    stated 0 -- the deck's record says where prep placed the atoms, not
    where these are.

    A ``.XV`` no run of ours holds is refused: the flag says a run is there,
    and nothing declares this file's atoms.
    """
    from .deck_record import DeckRecordUnreadable
    from .runs import OrderUnstated, run_of, view_of

    run = run_of(xv_path)
    if run is None:
        raise click.ClickException(
            f"--from-run: no run of ours holds {xv_path} -- nothing marks its "
            f"folder as part of a calculation ({CALCDIR_FILE}, or {TASK_FILE} "
            f"above it), so nothing declares its "
            f"atoms.  Without --from-run the {SIESTA_XV} converts on its "
            f"own.")
    try:
        view = view_of(run, output=run.stdout, n_atoms=struct.n_atoms,
                       lattice=[[float(v) for v in row]
                                for row in struct.cell])
    except DeckRecordUnreadable as exc:
        raise click.ClickException(f"--from-run: {exc}") from exc
    from .structure import atom_count_in
    said = view.declared
    stated = atom_count_in(said.atom_metadata)
    if said.atom_metadata_for() is not None and stated != struct.n_atoms:
        raise click.ClickException(
            f"--from-run: {said.deck.name} declares labels for {stated} "
            f"atoms, and {xv_path.name} holds {struct.n_atoms} -- they are "
            f"not one run's.")
    try:
        struct, restored = view.in_user_order(struct, xv_path.name)
    except OrderUnstated as exc:
        raise click.ClickException(f"--from-run: {exc}") from exc
    told = sorted(view.info or {})
    box = view.engine_box
    if view.atom_metadata or (box is not None and box.axis_kind) or told:
        held_labels = struct.held_labels_words()
        return struct, (f"from the run's deck {said.deck.name} — axes "
                        f"{','.join(struct.axis_kind)}, "
                        f"{held_labels + ', ' if held_labels else ''}"
                        f"{len(struct.labels())} label(s) in the region store"
                        + (f"; info: {', '.join(told)}" if told else "")), \
            restored
    where = (f"its deck {said.deck.name}" if said.deck is not None
             else "no deck of its run here")
    return struct, (f"the run declares nothing about its atoms ({where}); "
                    f"defaults (axes {','.join(struct.axis_kind)})"), restored


@cli.command("monitor",
             short_help="the job monitor, on a run you point it at",
             context_settings={"ignore_unknown_options": True,
                               "help_option_names": []})
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def cmd_monitor(args) -> None:
    """Run the monitor every job runs beside it, from the package: the same
    command line as ``mb_monitor.pyz``,
    handed to ``monitor.main`` whole -- ``--dir`` names the run's directory,
    ``--help`` lists the rest.  One command line, so the two cannot drift.
    """
    from . import monitor as _mon
    raise SystemExit(_mon.main(list(args), prog=as_typed("monitor")))


# --------------------------------------------------------------------- #
#  serve subcommand (Flask web UI)                                      #
# --------------------------------------------------------------------- #


def _enforce_tls_for_remote_bind(host: str, ssl_ctx,
                                  allow_insecure: bool) -> None:
    """Refuse to bind a non-loopback host without TLS.  This is
    molbuilder's "you can't just publish your projects/ tree on the
    public internet by mistake" guard: cleartext over a real network is
    two attacks in one (passive sniffing + active tampering), and what
    is sniffed includes the session cookie.

    **It checks host and TLS, and deliberately not auth**
    (`deployment.md` § 1).  Auth is opt-in, so the two are independent
    questions and TLS answers neither of them -- which is why the
    message below says so rather than implying a `--cert` makes this
    safe (`access-control.md` §§ 1.1, 2, 3.2).

    Operators who genuinely want plain HTTP on a non-loopback host
    (e.g., behind a TLS-terminating reverse proxy on the same
    machine) can pass ``--allow-insecure-binding`` to bypass; we
    still print a loud warning so the choice is visible in logs.

    See ``docs/ops/deployment.md`` for the recommended deployment
    shapes (reverse proxy + auth gateway).
    """
    if _is_loopback(host):
        return
    if ssl_ctx is not None:
        return
    if allow_insecure:
        click.echo(
            f"WARNING: --host={host} binds a non-loopback interface "
            f"WITHOUT TLS.  --allow-insecure-binding bypasses the "
            f"safety check.  Make sure your reverse proxy terminates "
            f"TLS and gates auth.",
            err=True,
        )
        return
    raise click.UsageError(
        f"--host={host} is not a loopback address and there is no TLS, "
        f"so every request crosses the network in clear text -- the "
        f"session cookie included.\n\n"
        f"WHAT IS BEHIND IT depends on your `auth` section, which this "
        f"guard does not look at: with providers configured, every "
        f"non-public endpoint needs a session and /api/* answers 401; "
        f"with no `auth` section there is no sign-in at all, and the "
        f"projects/ tree is served read + write + delete to anyone who "
        f"can reach the interface.\n\n"
        f"For a real deployment you have three reasonable options:\n"
        f"  1. Pass --cert / --key to enable TLS.  TLS IS NOT "
        f"AUTHENTICATION -- it encrypts the wire and gates nothing; if "
        f"sign-in is not on, turn it on too (`{as_typed('auth-setup')}`).\n"
        f"  2. Put molbuilder behind a reverse proxy that adds TLS + "
        f"auth (recommended).\n"
        f"  3. Pass --allow-insecure-binding to override this check "
        f"(only sensible when something OUTSIDE molbuilder gates "
        f"access -- a same-host proxy, a VPN tunnel, etc.).\n"
    )


def _print_oauth_redirect_hint_if_auth_on(scheme, host, port):
    """When ``auth`` is configured in ``molbuilder.json``, print the
    callback URL for each configured OAuth provider so the operator
    can register them in the respective consoles without guessing.

    Each OAuth provider (google / github / microsoft / orcid) has its
    own console + its own Authorized-redirect-URIs list; molbuilder
    derives a per-provider URL of the form
    ``<scheme>://<host>:<port>/oauth-callback/<provider_id>``.  CAS
    providers use a separate callback path and are skipped here (CAS
    "service" URLs are auto-derived at request time and don't need
    pre-registration in the same way).

    We can't construct the full URL with certainty (``--host`` may be
    ``0.0.0.0`` for "bind every NIC"; the public hostname might be
    different from any local interface; a reverse proxy may rewrite
    the host).  We print best-guess URLs using the bind address and
    note that the operator must swap the host part for their public
    hostname if relevant.
    """
    try:
        from .runtime_config import OAUTH_KINDS, read_config, get_providers
        cfg = read_config()
    except Exception:
        return  # bad / missing config -- handled elsewhere
    providers = get_providers(cfg)
    oauth_providers = [p for p in providers if p["kind"] in OAUTH_KINDS]
    if not oauth_providers:
        return

    click.echo(
        "\nOAuth: each configured provider has its own console "
        "where you must register the redirect URI below as an "
        "'Authorized redirect URI' (Google), 'Authorization "
        "callback URL' (GitHub), 'Redirect URI' (Microsoft), or "
        "'Redirect URI' (ORCID):",
        err=True,
    )
    from .web.auth import oauth_callback_path
    for p in oauth_providers:
        guess = (f"{scheme}://{_url_host(host)}:{port}"
                 f"{oauth_callback_path(p['id'])}")
        click.echo(f"  {p['id']:>14s}  ({p['kind']:>9s})  ->  {guess}",
                    err=True)
    click.echo(
        "(If --host is 0.0.0.0 or you sit behind a reverse proxy, "
        "swap the host part for your public hostname -- the "
        f"{oauth_callback_path('<id>')} path is the only fixed bit.)\n",
        err=True,
    )


def _resolve_tls(cert_cli, key_cli):
    """CLI flags > the machine config > (None, None).

    Reads cert/key from the machine config through
    `runtime_config.get_tls`.  ONE shape -- ``"tls": {"cert": ..., "key":
    ...}``; the flat top-level ``cert``/``key`` is refused by name
    (`runtime_config._FLAT_TLS_RETIRED`).  A partial
    pair (cert without key or vice versa) is reported on stderr and
    falls back to HTTP.

    Readability of the resolved paths is NOT checked here -- this
    function only resolves the precedence chain, so it stays pure
    and the tests don't need to touch the filesystem.
    ``_refuse_an_unsafe_bind`` invokes ``_check_tls_readable`` immediately
    after resolution so the failure surfaces as a clean
    ``click.UsageError`` instead of the bare ``PermissionError`` Werkzeug
    raises from ``load_cert_chain`` deep in the stack.
    """
    cert, key = cert_cli, key_cli
    if cert and key:
        return cert, key
    try:
        tls = get_tls(read_config())
    except RuntimeConfigError as exc:
        # Translate the L1 domain exception into the click surface.
        raise click.UsageError(str(exc)) from None
    cert = cert or tls.get("cert")
    key  = key  or tls.get("key")
    if (cert and not key) or (key and not cert):
        click.echo(
            "molbuilder: cert/key pair incomplete -- falling back to HTTP",
            err=True,
        )
        return None, None
    return cert, key


def _check_tls_readable(cert, key) -> None:
    """Verify the resolved TLS cert + key are readable by THIS process
    before handing them to Werkzeug.

    Raises ``click.UsageError`` with a concrete fix suggestion when
    either file is missing or unreadable.  No-op when ``cert`` or
    ``key`` is falsy (the caller has already decided no TLS is in
    play).

    The reason this is a *pre-flight* rather than letting Werkzeug
    discover the problem: ``load_cert_chain`` raises a bare
    ``PermissionError`` deep in the stack with no indication of
    which file failed (cert vs key), and the operator is left to
    diff two paths against ``ls -l`` output to figure out which one
    they need to chmod.  The typical cause is a Let's Encrypt
    install where ``/etc/letsencrypt/live/<domain>/privkey.pem`` is
    root-owned + mode 0600 while molbuilder runs as an unprivileged
    user; the error message points at the standard fix (reverse
    proxy from docs/ops/deployment.md) so the operator doesn't reach
    for ``chmod 0644 privkey.pem`` instead.
    """
    if not cert or not key:
        return
    failures = []
    for label, path in (("cert", cert), ("key", key)):
        try:
            # Just open + close: matches what Werkzeug's
            # ``load_cert_chain`` does and surfaces the exact OS
            # error (Permission denied / No such file / Is a
            # directory) without us having to enumerate the cases.
            # ``os.access`` would be wrong here -- it can lie under
            # ACLs / sudo / Linux capabilities.
            with open(path, "rb"):
                pass
        except OSError as exc:
            failures.append(
                f"  {label}: {path}\n"
                f"    {type(exc).__name__}: {exc.strerror}"
            )
    if not failures:
        return
    raise click.UsageError(
        "TLS cert/key unreadable by this process:\n"
        + "\n".join(failures)
        + "\n\nTypical fix when the paths point at a system-managed "
          "cert store (e.g., Let's Encrypt's "
          "/etc/letsencrypt/live/<domain>/):\n"
          "  * Don't read those paths directly from molbuilder.  Put "
          "molbuilder behind a reverse proxy (nginx / Caddy) that "
          "owns TLS termination and forwards plain HTTP to molbuilder "
          "on 127.0.0.1.\n"
          "  * Or: copy cert + key into a directory the molbuilder "
          "user can read (mode 0600 on the key) and point "
          "molbuilder.json at the copy.  Add a renewal hook so the "
          "copy stays in sync.\n"
          "  * Or (less clean): add the molbuilder user to the group "
          "that owns the key + ``chmod g+r``.  Survives renewal "
          "iff the system installer preserves group + mode."
    )


def _refuse_an_unsafe_bind(host, cert, key, allow_insecure, no_auth):
    """Every reason this (host, TLS, auth) combination must not start.

    **One place, because `start` has to ask BEFORE it detaches.**  `serve
    start` reaches `cmd_serve` as a CHILD, after `daemonize()`, where a
    refusal would go to the log while the terminal had already printed
    "starting in the background" and exit 0.

    Returns the ssl context `cmd_serve` then runs with, so the resolution is
    not spelled twice (D4: two implementations of one rule drift).
    """
    if no_auth:
        # Auth-free is a LOCAL-ONLY convenience: refuse anything but a
        # loopback bind so an unauthenticated server is never reachable off
        # the machine.
        if not _is_loopback(host):
            raise click.ClickException(
                f"--no-auth requires a loopback --host (got {host!r}); "
                "refusing to start an unauthenticated server on a "
                "non-loopback interface.")
        return None                      # --no-auth never gets TLS
    cert, key = _resolve_tls(cert, key)
    _check_tls_readable(cert, key)
    ssl_ctx = (cert, key) if cert and key else None
    _enforce_tls_for_remote_bind(host, ssl_ctx, allow_insecure)
    return ssl_ctx


@cli.command("auth-setup",
              short_help="generate molbuilder.json's auth block for "
                         "ASU CAS and/or Google OAuth (interactive)")
@click.option("--provider", type=click.Choice(["asu", "google", "both"]),
              default=None,
              help="which provider(s) to wire up.  Default: prompt.")
@click.option("--asurite", default=None,
              help="ASU username for the CAS allowlist.  Default: the "
                   "current system user (``getpass.getuser()``).")
@click.option("--google-email", default=None, multiple=True,
              metavar="EMAIL",
              help="Google-account email allowed to sign in via OAuth.  "
                   "May be passed multiple times.  Default: prompt.")
@click.option("--hosted-domain", default=None, multiple=True,
              metavar="DOMAIN",
              help="restrict Google sign-in to Workspace accounts in "
                   "DOMAIN (e.g. 'asu.edu').  May be passed multiple "
                   "times.  Default: no restriction.")
@click.option("--force", is_flag=True,
              help="replace the auth providers molbuilder.json already "
                   "carries.  Everything else -- in `auth` and outside it "
                   "-- survives: the write is a merge.")
def cmd_auth_setup(provider, asurite, google_email, hosted_domain, force):
    """Interactive wizard to wire up sign-in for molbuilder's server.

    Generates a ``molbuilder.json`` carrying one or both of:

    \b
      - ASU CAS    (https://weblogin.asu.edu/cas)
      - Google OAuth (your Google Cloud project's client_id + secret)

    Hard-coded into the wizard:

    \b
      * The CAS principal (== the ASU username) defaults to the
        SYSTEM USER ACCOUNT (``getpass.getuser()``).  No other
        identifier is assumed anywhere in molbuilder; the username
        you log in to the server with is the username CAS will
        authenticate against.
      * The Google OAuth client secret is prompted via ``getpass``
        (hidden input, no echo, no shell history) and written to its
        fixed home, ``<config dir>/secrets/google_client_secret``, with
        mode 0600; molbuilder.json does not name it.
      * molbuilder.json itself is written mode 0600.

    The session key is NOT this wizard's.  The server creates
    ``<config dir>/secrets/secret_key`` on its first start and reads it from then
    on.

    Re-running is idempotent except for the Google client secret, which is
    re-prompted each run.  ``--force`` replaces the providers list and
    nothing else: the write is a merge through
    ``runtime_config.write_config_scope``, the one door for this file, so ``auth.trust_proxy`` and every other section survive.

    Where the file lives: the machine config has ONE location, the config
    directory, and the door resolves it -- so the auth block cannot land in
    a file nothing consults.  A ``./molbuilder.json`` in the launch
    directory is not read, and is left alone.
    """
    import getpass

    from . import auth_setup as _as

    # 0. Say what is already wrong about this machine's config ---------
    #
    # BEFORE THE WIZARD ASKS ANYTHING, because all three warnings are about
    # the file it is about to write into and the directory it will write it
    # in.  To stderr, so it reaches a person without entering piped output.
    from .placement import machine_config_warnings
    for _warning in machine_config_warnings():
        click.echo(_warning, err=True)

    # 1. Pick providers ------------------------------------------------
    if provider is None:
        click.echo("Pick provider(s):", err=True)
        click.echo("  1) ASU CAS only", err=True)
        click.echo("  2) Google OAuth only", err=True)
        click.echo("  3) Both", err=True)
        choice = click.prompt("Choice [1/2/3]",
                              type=click.Choice(["1", "2", "3"]),
                              show_choices=False)
        provider = {"1": "asu", "2": "google", "3": "both"}[choice]
    want_asu = provider in ("asu", "both")
    want_google = provider in ("google", "both")

    # 2. Resolve target paths -----------------------------------------
    #
    # THE WIZARD WRITES THE FILE THE READER WILL READ, through the reader's
    # own door: `write_config_scope` asks `machine_config_path` for the one
    # location, merges over what is there, validates the merge and writes
    # it 0600.
    from .runtime_config import machine_config_path, write_config_scope
    output_path = machine_config_path()
    from .config_dir import client_secret as _secret_home
    google_secret_file = _secret_home("google")

    # 3. Bail early on clobber unless --force --------------------------
    #
    # WHAT IS WORTH GUARDING IS A PROVIDERS LIST, NOT A FILE: the write is a
    # merge, so a seeded molbuilder.json (`envs init-config`, 2026-09-08 --
    # activation plus the comment keys) has nothing in it to clobber.  Read
    # through the server's reader: a file the server would refuse stops the
    # wizard HERE, before it asks for a secret, and there is no --force past
    # that -- overwriting a config a person could not read would let a
    # hand-edit's typo erase the auth providers and TLS paths (R10).
    try:
        prior = read_config()
    except RuntimeConfigError as exc:
        click.echo(f"Error: {exc}", err=True)
        click.echo("Nothing written; fix that (or move the file aside) and "
                   "run the wizard again.", err=True)
        sys.exit(2)
    prior_auth = prior.get("auth")
    if (isinstance(prior_auth, dict) and prior_auth.get("providers")
            and not force):
        click.echo(
            f"Error: {output_path} already carries auth providers.  Re-run "
            f"with --force to replace them; everything else in the file, "
            f"and in `auth`, survives.",
            err=True,
        )
        sys.exit(2)

    # 4. ASU CAS entry -------------------------------------------------
    providers: list = []
    if want_asu:
        sys_user = getpass.getuser()
        if asurite is None:
            asurite = click.prompt(
                "ASURITE (ASU username) for the CAS allowlist",
                default=sys_user,
            )
        entry = _as.build_asu_cas_entry(asurite)
        providers.append(entry)
        click.echo(
            f"  + ASU CAS configured for "
            f"{entry['allowed_users'][0]}",
            err=True,
        )

    # 5. Google OAuth entry --------------------------------------------
    if want_google:
        click.echo("", err=True)
        click.echo(
            "Google OAuth setup -- you'll need the OAuth client you "
            "created at https://console.cloud.google.com/apis/credentials",
            err=True,
        )
        client_id = click.prompt("  Google OAuth client_id")
        # getpass.getpass: no terminal echo, no shell history.
        client_secret = getpass.getpass(
            prompt="  Google OAuth client_secret (input hidden): ",
        )
        if not client_secret.strip():
            click.echo(
                "Error: client_secret is empty.  Aborting; nothing "
                "written.",
                err=True,
            )
            sys.exit(2)
        # Allowed emails: --google-email overrides; otherwise prompt.
        if google_email:
            emails = list(google_email)
        else:
            click.echo(
                "  Allowed Google-account email(s).  Press Enter on "
                "an empty line to finish.",
                err=True,
            )
            emails = []
            while True:
                e = click.prompt(
                    f"    email {len(emails)+1}",
                    default="", show_default=False,
                )
                if not e:
                    if not emails:
                        click.echo(
                            "    (need at least one)", err=True,
                        )
                        continue
                    break
                emails.append(e)
        # The entry names no secret; the secret goes to its fixed home
        # once the config has been accepted, below.
        entry = _as.build_google_entry(
            client_id=client_id,
            allowed_users=emails,
            hosted_domain=list(hosted_domain) if hosted_domain else None,
        )
        providers.append(entry)

    # 6. Merge the auth block into the machine config ------------------
    #
    # THE SERVER'S OWN VALIDATOR, ONCE: `write_config_scope` validates the
    # merge before it writes, so the wizard cannot emit what the server
    # would refuse at startup.  Google's secret is written only once the
    # config has been accepted.
    auth_block = _as.build_auth_block(providers=providers)
    try:
        write_config_scope({"auth": auth_block})
    except RuntimeConfigError as exc:
        click.echo(f"Error: not written -- {exc}", err=True)
        sys.exit(2)
    if want_google:
        _as.write_secret_file(google_secret_file, client_secret.strip())
        click.echo(
            f"  + Google OAuth configured for {len(emails)} "
            f"allowed email(s); secret stored at {google_secret_file}",
            err=True,
        )

    click.echo("", err=True)
    click.echo(f"Wrote {output_path} (mode 0600)", err=True)
    click.echo("", err=True)
    click.echo("Next steps:", err=True)
    click.echo("  " + as_typed("serve", "start", "--port", "8888",
                               "--host", "127.0.0.1"), err=True)
    click.echo(
        "  (the session key is the server's: created at "
        "<config dir>/secrets/secret_key on its first start and kept from then on)",
        err=True,
    )
    if want_google:
        click.echo("", err=True)
        click.echo(
            "Add this callback URL to your Google OAuth client's "
            "'Authorized redirect URIs':", err=True,
        )
        from .web.auth import oauth_callback_path
        click.echo(
            f"  http://localhost:8888{oauth_callback_path('google')}",
            err=True,
        )
        click.echo(
            "  (adjust host/port to match your tunnel + --port).",
            err=True,
        )


def _indices(text: str):
    """A comma list of atom indices, as typed: whole numbers from 0."""
    try:
        return [int(t) for t in text.split(",") if t.strip()]
    except ValueError:
        raise click.BadParameter(f"{text!r}: atom indices, from 0, "
                                 f"comma-separated (0,5)")


@cli.command("examples",
             short_help="molbuilder's example notebooks, written into the "
                        "projects tree's notebooks/examples")
def cmd_examples():
    """Write molbuilder's example notebooks into the projects tree's
    notebooks/examples/ -- each as molbuilder ships it, the current version
    in place of the one there -- and say what was done to each: written,
    replaced, or kept where it is the shipped one already.  A file there that
    molbuilder does not ship is left alone; keep an example you change under
    another name.  Every installation does the same (``envs init-config``,
    which ``envs bootstrap`` runs); the Jupyter tab opens them there.

    Example::

        molbuilder examples
    """
    from .projects import examples_dir, write_examples
    where = examples_dir()
    try:
        written = write_examples()
    except OSError as exc:
        raise click.ClickException(
            f"molbuilder's example notebooks could not be written into "
            f"{where}: {exc.strerror or exc}") from None
    click.echo(f"molbuilder's example notebooks, in {where}:")
    for done in written:
        click.echo(f"  {done.path.name}: {done.said}")


@cli.command("atom-index",
             short_help="which index a file's atoms are listed by, and both "
                        "indices of each")
@click.argument("path", type=click.Path(exists=True))
@click.option("--to-engine", "to_engine", default=None, metavar="I,J",
              help="user indices (from 0) to translate to engine indices.")
@click.option("--to-user", "to_user", default=None, metavar="I,J",
              help="engine indices (from 0) to translate to user indices.")
def cmd_atom_index(path, to_engine, to_user):
    """The atom index map of a file or a run folder: which index its atoms are listed by -- the user's (the
    structure the user built or cited) or the engine's (the order the run
    gave the engine) -- and both indices of each atom, every index counted
    from 0; where it came from said first -- the file itself, its sidecar,
    or its run's deck.  With --to-engine or --to-user, those indices
    translated.  Nothing is written.

    Examples::

        molbuilder atom-index projects/P/transport/T/05_transmission/run-0/v0.2
        molbuilder atom-index T.transport.nc --to-engine 0,5
    """
    from .atom_index import AtomIndexUnknown, atom_index_map
    from .atom_permutation import (AtomIndexError, LISTED_BY_ENGINE,
                                   LISTED_BY_USER, LISTED_NOT_STATED)
    try:
        atoms = atom_index_map(path)
    except (AtomIndexUnknown, AtomIndexError, OSError, ValueError) as exc:
        raise click.ClickException(str(exc))
    listed = {LISTED_BY_USER: "user index", LISTED_BY_ENGINE: "engine index",
              LISTED_NOT_STATED: "an order nothing states, read as user index"}
    click.echo(f"{path}: atoms listed by {listed[atoms.listed_by]} "
               f"-- stated by {atoms.stated_by or path}")
    click.echo("every index below counts from 0; a view numbers an atom "
               "its index + 1")
    if atoms.said:
        click.echo(f"note: {atoms.said}")
    try:
        if to_engine is not None:
            got = atoms.map_to_engine_index(_indices(to_engine))
            click.echo(f"user index {to_engine} -> engine index "
                       f"{','.join(str(i) for i in got)}")
            return
        if to_user is not None:
            got = atoms.map_to_user_index(_indices(to_user))
            click.echo(f"engine index {to_user} -> user index "
                       f"{','.join(str(i) for i in got)}")
            return
    except AtomIndexError as exc:
        raise click.ClickException(str(exc))
    click.echo(f"{'row':>5}  {'user index':>10}  {'engine index':>12}")
    show = lambda v: "-" if v is None else str(v)
    for k, row in enumerate(atoms.table()):
        click.echo(f"{k:>5}  {show(row['user_index']):>10}  "
                   f"{show(row['engine_index']):>12}")


@cli.group("frameset",
           short_help="a mode's frame set: one vibration mode as one "
                      "multi-frame structure pair a transport calculation "
                      "cites")
def frameset_group():
    """A mode's frame set: one vibration
    mode written as one multi-frame structure pair, in the state you name,
    its frames at the nodes of that state's own Gauss rule and each its
    weight -- the pair a transport calculation cites, every frame a point
    and their weighted average its result."""


def _in_the_tree(ctx, param, value):
    """A path of the projects tree, as ``--bundle`` and ``--structure``
    read one (`job-contracts.md` § 2.5b): a relative one from the tree's
    root, and every one inside it -- the one fence, `projects.contain`."""
    from .projects import OutsideRoot, at
    try:
        return at(value)
    except OutsideRoot as exc:
        raise click.BadParameter(
            f"{value!r} is not inside the projects tree ({exc.root}): "
            f"{exc.reason}.  Paths are read from the tree's root.")


@frameset_group.command("from-mode")
@click.argument("run", callback=_in_the_tree)
@click.option("--mode", "mode", type=int, required=True,
              help="the mode, counted as the vibration result counts it "
                   "(from 1, ascending frequency).")
@click.option("--temperature", "temperature", type=float, default=None,
              metavar="KELVIN",
              help="the thermal state's temperature -- the junction's, or a "
                   "pumped mode's effective one -- in K, 0 or more.")
@click.option("--mean-quanta", "mean_quanta", type=float, default=None,
              metavar="N",
              help="the thermal state named by its mean number of quanta.")
@click.option("--quanta", "quanta", type=int, default=None, metavar="N",
              help="n quanta exactly, a whole number, 0 or more.")
@click.option("--nodes", type=click.Choice([str(n) for n in OFFERED_NODES]),
              default=str(DEFAULT_NODES), show_default=True,
              help="the state's own Gauss rule's frames: the default, or "
                   "more as its check.")
@click.option("--out", "out", required=True, callback=_in_the_tree,
              help="the pair's .xyz to write, in the projects tree; its "
                   ".molstruct.json beside it.")
def cmd_frameset_from_mode(run, mode, temperature, mean_quanta, quanta,
                           nodes, out):
    """Write vibration RUN's mode as one multi-frame pair: one frame at
    each node of the state's own Gauss rule, each with its weight, the
    first the geometry the Hessian was taken at (the rule's middle node).
    The state is asked every time: --temperature (thermal), --mean-quanta,
    or --quanta.  RUN is
    the vibration run's folder -- or a folder inside it (a call's), read
    as that run, or its stage's or its calculation's, read as the stage's
    newest run; the run read is named by a note, and first in a refusal --
    and OUT the pair's .xyz, each read from the projects tree as --bundle
    is.  A pair already at OUT is refused, never written over.

    Example::

        molbuilder frameset from-mode P/spectrum/V/01_freq/run-0 \\
            --mode 7 --temperature 300 --out P/structure/mode7.xyz
    """
    from .vibration_frames import (FrameSetError, StateRefused,
                                   doors_chain, frameset_from_mode)
    try:
        # THE CHOICE TYPED, AS A CHAIN (`engines/vibration-frames.md` § 6):
        # --temperature the thermal state at it, --mean-quanta the thermal
        # state of that mean, --quanta n quanta exactly.
        chain = doors_chain(temperature_k=temperature,
                            mean_quanta=mean_quanta, quanta=quanta)
        got = frameset_from_mode(run, mode=mode, out=out, chain=chain,
                                 nodes=int(nodes))
    except StateRefused as exc:
        # A STATE NAMED AS NONE IS HOW THE COMMAND WAS TYPED: a usage
        # error, exit 2 (`conventions.md` § 3).
        raise click.UsageError(str(exc))
    except FrameSetError as exc:
        raise click.ClickException(str(exc))
    click.echo(f"wrote {got.path} -- mode {mode}, {len(got.frames)} frames "
               f"(and its .molstruct.json)")
    # IN THE WORDS THE PAGE PRINTS TOO, from their one home
    # (`vibration_frames.ModeFrames`, `web/spectra.md` § 4.3): the state, what
    # it holds, each frame as every message names one.
    click.echo(f"  {got.state}")
    click.echo(f"  {got.holds}")
    for line in got.frame_lines:
        click.echo(f"  {line}")
    # THE BOND CHECK'S NUMBERS (`engines/vibration-frames.md` § 4.1), its
    # sentence a note below where a straight-line stretch exceeds its
    # bond's width.
    if got.straight_line_stretch:
        click.echo(f"  {got.straight_line_stretch}")
    for line in got.said:
        click.echo(f"note: {line}")


@cli.command("runtime-info",
             short_help="dump runtime_info as JSON sidecar from a SIESTA / PySCF output")
@click.argument("input_path", metavar="input")
@click.option("--out", "out_path", default=None,
              type=click.Path(dir_okay=False),
              help=f"Output JSON path.  Default: "
                   f"``<base>{ROLE_RUNTIME_INFO}`` next to the input -- "
                   f"``<base>`` the stem its own role leaves, one per run; "
                   f"a name no role reads back needs --out.  Use ``-`` for "
                   f"stdout.")

def cmd_runtime_info(input_path, out_path):
    """Parse a SIESTA / PySCF / .molwatch.log file and write its
    ``runtime_info`` dict to a JSON sidecar for offline / CLI consumers.

    The same dict the watcher streams to the Results tab -- includes
    ``siesta_build`` (version, parallelisations, ELPA linkage, ...),
    ``siesta_diag`` (algorithm, ELPA GPU key, grid, ...), ``convergence_targets``,
    ``frozen_atoms``, etc.  Useful for post-processing scripts that
    want to verify what build / diagonalizer a run actually used
    without running the full live watcher.

    Examples::

        molbuilder runtime-info job.out
        # -> writes job.runtime_info.json next to job.out

        molbuilder runtime-info job.out --out - | jq '.siesta_diag'
        # -> stream to jq for inspection

    The file and the stream are one text, the one shape of every JSON
    file molbuilder writes (`persist.json_text`).
    """
    from .parse import ParseError
    detect_parser = _trajectory_parser_for

    # A FOLDER FIRST, in the registry's one sentence, as `watch parse` and
    # `watch tail` say it -- before the run's file names are asked of it.
    _refuse_a_directory(input_path)
    found = _say_a_file_is_not_its_run(input_path)
    if out_path is None:
        # Default: THE RUN'S `<base>.runtime_info.json`, the catalogue's row
        # (`runfiles.ROLE_RUNTIME_INFO`) -- one per run: a file of a run of
        # ours is named by the run's names (its engine's files on the label
        # alone, ``H2.MD.nc``, too); any other beside it, on the stem its
        # own role leaves (`runfiles.named_beside`): ``job.out``,
        # ``job.molwatch.log`` and ``job_geom_optim.xyz`` all give
        # ``job.runtime_info.json``.  A name no role reads back is refused
        # before anything is read: ``--out`` names the file.
        from .runfiles import named_beside
        in_path = Path(input_path)
        name = (found[0].names.name(ROLE_RUNTIME_INFO) if found is not None
                else named_beside(in_path.name, ROLE_RUNTIME_INFO))
        if name is None:
            raise click.ClickException(
                f"{in_path.name} is named by no role molbuilder reads back, "
                f"so its runtime info has no name beside it -- name the file "
                f"with --out")
        out_path = str(in_path.with_name(name))

    with _resolve_input_path(input_path) as resolved:
        try:
            parser = detect_parser(resolved)
            # INSIDE the try: `parse()` raises ParseError too -- a readable
            # trajectory whose stem is not a legal run label is the shipped
            # case.
            traj = parser.parse(resolved)
        except ParseError as e:          # incl. AmbiguousFormatError
            click.echo(f"Error: {e}", err=True)
            sys.exit(2)

    # frozen_atoms is a Python set in-memory; convert to a sorted list
    # for JSON.  Any other non-JSON-native types should fail loudly so
    # we notice the schema drift -- don't paper over with default=str.
    runtime_info = dict(traj.runtime_info or {})
    if "frozen_atoms" in runtime_info and isinstance(
            runtime_info["frozen_atoms"], (set, frozenset)):
        runtime_info["frozen_atoms"] = sorted(runtime_info["frozen_atoms"])
    # WHICH INDEX ITS ATOMS ARE LISTED BY -- the frozen atoms among them --
    # stated in the file this writes (`model/overview.md` § 2.2b).
    atoms = _file_atoms(input_path, traj)
    if atoms is not None:
        runtime_info[MAP_KEY] = atoms

    if out_path == "-":
        from .persist import json_text
        click.echo(json_text(runtime_info), nl=False)
        return

    out = Path(out_path)
    # Through the one writer, in the one shape of a JSON file molbuilder
    # writes (`persist.write_json`): a later parse reads this file, and a
    # half-written one is a parse error pointing at the wrong thing (I7).
    from .persist import write_json
    write_json(out, runtime_info)
    click.echo(f"wrote {out}", err=True)


# The supervisor protocol lives in a leaf module that imports NOTHING, so this
# parent can read it without importing the application it restarts -- which is
# the property that lets a child failing to import leave the supervisor alive.
from .reload_protocol import (RELOAD_EXIT_CODE, SUPERVISED_ENV,
                              server_environment)


def _supervise_forever() -> int:
    """Run this same command as a child, and respawn it on RELOAD_EXIT_CODE.

    The shape is Werkzeug's reloader, minus the file watcher: a parent that
    NEVER IMPORTS APPLICATION CODE, whose only job is to start a child and
    start another when that one asks.  That is what makes it robust -- the
    parent cannot be broken by the code it restarts.

    The watcher is deliberately absent (docs/archive/2026-08-19-server-reload-plan.md § 3.1).
    Werkzeug's reloader stat-polls every imported module once a second and
    fires on ANY mtime change, so a chunked editor write or a `git checkout`
    touching fifty files reloads against a momentarily inconsistent tree and
    the child comes up importing half a module.  Here a person says when it is
    ready.

    The child is handed SUPERVISED_ENV, which does two things at once: it is
    how the child knows to run the server instead of becoming a supervisor
    itself (without it, `--supervise` would fork forever), and it is what tells
    `create_app` a restart is possible at all, so the reload route may exist.
    """
    import subprocess

    env = server_environment(os.environ)
    args = [sys.executable, "-m", MODULE, *sys.argv[1:]]
    from .serve_daemon import child_exit_action, flapping
    _crashes: list = []
    while True:
        try:
            code = subprocess.call(args, env=env)
        except KeyboardInterrupt:
            # Ctrl-C reaches the whole foreground process group, so the child
            # is already stopping; the parent must not print a traceback over
            # its shutdown.  128+SIGINT is what a shell reports for this.
            return 130
        if child_exit_action(code) == "exit":
            return code
        if code == RELOAD_EXIT_CODE:
            click.echo("molbuilder: reload requested -- starting a fresh "
                       "server", err=True)
            continue
        if code < 0:
            # KILLED BY A SIGNAL: a hung child that somebody killed by hand
            # must come back.  Flap-guarded through the same pure policy the daemon uses.
            import time as _time
            _crashes.append(_time.monotonic())
            if flapping(_crashes, _time.monotonic()):
                click.echo("molbuilder: two crashes within 30s -- giving "
                           "up rather than flapping", err=True)
                return 1
            click.echo(f"molbuilder: server died by signal {-code}; "
                       f"starting a fresh one (the hung-child repair)",
                       err=True)


@cli.command("notify-token",
              short_help="issue a run-report signing key for one user, and "
                         "say where to put it")
@click.argument("user")
@click.option("--host", default=None,
              help="the server as the JOB will reach it, e.g. "
                   "https://host:8888.  The route segment is appended for "
                   "you; used only to print the file to save on the cluster.")
@click.option("--route", default=None,
              help="reuse an existing route segment instead of generating "
                   "one.  Rarely needed: a second key READS the segment out "
                   "of the key file and joins it automatically.  Letters, "
                   "digits, '-' and '_' only -- it is one path component of "
                   "the URL the job posts to.")
@click.option("--channel", default=_LISTENER_CHANNEL,
              help="the name this listener is called on the cluster.  It is "
                   "what a job request ticks, so re-issuing under the same "
                   "name replaces the credential and no job request changes.")
@click.option("--replace", is_flag=True,
              help="reissue for a user who already has one.  The old key "
                   "stops working immediately.")
def cmd_notify_token(user, host, route, channel, replace):
    """Issue a signing key so one person's jobs can report progress.

    Two files, two machines, one secret:

    \b
      * THIS machine (the server) gets `notify_keys`, which carries the
        route segment and maps the user to their key.  That file IS the
        switch: the listener is registered because it exists and names a
        route, and `molbuilder.json` needs nothing at all.
      * THE CLUSTER gets `notify`, holding the named channels the monitor
        reads beside a running job.  This adds one to it.

    Both are mode 0600 and neither is ever placed in `molbuilder.json`:
    the config carries PATHS.  It carried
    `notify_keys_file` and `notify_route` until 2026-08-31, which was one
    fact in two places -- a path to a file molbuilder had itself written,
    and a copy of a segment molbuilder had itself issued.  Both are retired
    and both are now refused.

    **The key signs the body and never travels.**  A bearer token -- what
    this issued until 2026-08-27 -- is on the wire on every report, so one
    capture yields a credential good forever and for any body.  A signature
    is valid for one exact body: it cannot be altered and cannot mint a new
    report.

    **The key is printed once, and that is a deliberate exception.**
    `auth-setup` never prints a secret, and is right not to -- a session
    key never leaves the server that made it.  This one is a SHARED secret
    by design: it has to reach a second machine, and the only thing that
    could carry it there without showing it to you is a channel molbuilder
    does not have.  Copy it now; it is not recoverable from the server's
    file in a form you can read back out of this command.

    **`serve` never generates or rotates these**.
    The counterpart lives on a cluster molbuilder cannot reach, so a
    startup rotation would leave every running job signing with the old key
    -- refused, costing those runs nothing, each refusal said only in its
    run's monitor log.  Rotating is this command with --replace, and then copying the
    new file across.
    """
    from . import auth_setup as _as
    from .config_dir import CHANNEL_NAME_RULE, is_channel_name
    from .monitor import default_notify_path, notify_keys_path
    from .web.blueprints.notify import listener_path

    if not is_channel_name(channel):
        raise click.UsageError(
            f"{channel!r} is not a channel name: {CHANNEL_NAME_RULE} -- it is "
            f"written into a job request and rendered into the monitor's "
            f"command line.")
    # NO --keys-file.  The key file has ONE home and the server reads only
    # that one (`web/app.py` asks `read_notify_keys()` with no path), so a flag
    # naming another would write a key nowhere that works.  A test that wants
    # another root sets MOLBUILDER_CONFIG_DIR, like everything else.
    # ONE DOOR (`auth_setup.issue_notify_key`), shared with the This-machine
    # tab.  Issuing written twice would be free to generate a second route
    # segment from the same file and silence everyone already set up.
    try:
        token, seg, existing_route = _as.issue_notify_key(
            user, route=route, replace=replace)
    except _as.NotifyKeyError as exc:
        raise click.UsageError(str(exc))
    base = (host or "https://YOUR-SERVER:8888").rstrip("/")
    client = _as.notify_recipe(f"{base}{listener_path(seg)}", token,
                               channel=channel)

    click.echo(f"\nIssued a run-report signing key for {user}.\n")
    click.echo(f"  server side, written now : {notify_keys_path()}  (0600)")
    click.echo( "  molbuilder.json needs    : nothing.  The file above IS the "
                "switch --")
    click.echo( "                             it carries the route, and the "
                "server reads it.")
    # AND WHEN IT READS IT: once, at startup.  `web/app.py` registers the
    # listener blueprint only if the file already names a route and holds keys,
    # and nothing re-reads it afterwards -- so the FIRST key issued against a
    # running server does not work until that server restarts.  Every report
    # gets a 404, which costs the job nothing and is said only in its run's
    # monitor log -- nowhere the person is looking.  Said here because this is
    # the moment the person can act on it; `run-reports.md` 4.4 carries the rule.
    if not existing_route:
        click.echo("")
        click.echo( "  RESTART THE SERVER        : this is the first key, so "
                    "the route did not exist")
        click.echo( "                             when the running server "
                    "started.  Until it is")
        click.echo( "                             restarted every report gets "
                    "a 404: the run goes")
        click.echo( "                             on, and each 404 is said only "
                    "in that run's")
        click.echo( "                             monitor log ([NOTIFY] ... not "
                    "delivered).")
        click.echo( "                             -- molbuilder's `serve "
                    "restart --port`, the")
        click.echo( "                             server's port after it.")
    if route and existing_route and route != existing_route:
        click.echo(f"\n  MOVED the route from {existing_route} to {seg} "
                   f"because you passed --route.")
        click.echo( "  Every key issued under the old segment stops working: "
                    "each report gets a 404,")
        click.echo( "  said only in its run's monitor log.")
    elif existing_route:
        click.echo(f"\n  joined the route already in that file ({seg}), so "
                   f"everybody already set up keeps working.")
    elif route:
        click.echo(f"\n  adopted the segment you passed ({seg}); it is now "
                   f"kept in the file.")
    else:
        click.echo(f"\n  first key here, so the route segment was generated: "
                   f"{seg}")
        click.echo( "  every later key joins it automatically -- there is "
                    "nothing to pass.")
    # THE WHOLE RULE, NOT TWO THIRDS OF IT (configuration.md § 2.1c).  The
    # config directory is $MOLBUILDER_CONFIG_DIR first, exactly as given, and
    # only then the XDG pair -- the order the This-machine page states
    # (this_machine.html).
    # DERIVED, never spelled: `relative_home` answers from the monitor's own
    # resolver.
    from .config_dir import CONFIG_DIR_SHELL, relative_home
    _notify_rel = relative_home(default_notify_path)
    click.echo(f"\nOn the CLUSTER this is the channel `{channel}`, in the "
               f"config directory's `{_notify_rel}`, mode 0600:\n")
    click.echo(client)
    click.echo(f"\n  cfg=\"{CONFIG_DIR_SHELL}\"")
    click.echo(f"  mkdir -p -m 700 \"$cfg/{Path(_notify_rel).parent.as_posix()}\"")
    click.echo(f"  # paste the JSON above into \"$cfg/{_notify_rel}\"")
    click.echo(f"  chmod 600 \"$cfg/{_notify_rel}\"")
    # MERGE, NOT OVERWRITE -- and it has to be said, because the file now
    # holds every channel rather than one destination.  Pasting over a file
    # that already has a Slack channel in it deletes that channel, and
    # silently: nothing is sent there and nothing says why.
    click.echo(f"\n  If `$cfg/{_notify_rel}` already exists, add `{channel}` "
               f"to its `channels` object")
    click.echo( "  instead of replacing the file -- pasting over it deletes "
                "the others, silently.")
    click.echo("\nOn an HPC login node $HOME is usually NFS-mounted and "
               "backed up.")
    click.echo("Setting XDG_CONFIG_HOME to somewhere local keeps the key "
               "off it.\n")
    click.echo("The key is shown ONCE. Copy it before this scrolls away.")
    click.echo(f"Then tick `{channel}` and what is worth a message on the "
               f"Task-setup tab;")
    click.echo("with nothing ticked a run still reports when it ends.\n")
    return 0


@cli.group("serve", short_help="run the browser UI (Flask + 3Dmol.js)")
def serve_group():
    """The web server, as verbs: ``start`` (background, logged, rotated),
    ``status`` / ``restart`` / ``stop`` (acting on your own instance,
    verified before signalled), and ``foreground`` (the terminal-bound
    development run).  A verb is named,
    never implied.
    """


#: The port every `serve` and `jupyter` verb defaults to.  One home, because
#: it is the ADDRESS those verbs act at: a default that differs between two
#: of them sends a stop to a server that is not the one just started.
_DEFAULT_SERVE_PORT = 8000

#: The address `serve` binds unless told -- loopback, which no remote client
#: can reach -- and where a server whose supervisor kept no address is asked.
_DEFAULT_SERVE_HOST = "127.0.0.1"


def _serve_port_flag(f):
    """``--port`` for a verb that ACTS ON a running molbuilder -- one
    decorator, so the verbs cannot drift apart about it (`plan.md` § 5n, J9).
    """
    return click.option(
        "--port", type=int, default=_DEFAULT_SERVE_PORT, show_default=True,
        help="the port molbuilder serves on -- the address this verb acts "
             "at.")(f)


def _serve_port_filter(f):
    """``--port`` for a verb that REPORTS -- optional, because *"which port?"*
    is the question the person is asking.

    Distinct from `_serve_port_flag` on purpose: an acting verb must be told
    exactly which server to stop, while a reporting one defaulting to 8000
    would tell somebody running on 8888 that nothing was running, with the
    port sitting on disk the whole time (`plan.md` § 5n, J14, the user's
    own).
    """
    return click.option(
        "--port", type=int, default=None,
        help="one server to report on.  Omit it and every server with a "
             "pidfile is surveyed.")(f)


def _serve_flags(f):
    """The flags ``foreground`` and ``start`` share -- one decorator, so
    the two verbs cannot drift apart about what a server accepts."""
    for opt in reversed([
        click.option("--host",  default=_DEFAULT_SERVE_HOST, show_default=True),
        # THE SAME OPTION THE OTHER VERBS TAKE.
        _serve_port_flag,
        click.option("--cert", type=click.Path(exists=True, dir_okay=False),
                     help="TLS cert (PEM).  Overrides molbuilder.json."),
        click.option("--key",  type=click.Path(exists=True, dir_okay=False),
                     help="TLS key (PEM).  Overrides molbuilder.json."),
        click.option("--allow-insecure-binding", is_flag=True,
                     help="Bypass the loopback-or-TLS guard.  Only sensible "
                          "when something outside molbuilder (proxy / VPN) "
                          "gates access."),
        click.option("--no-auth", is_flag=True,
                     help="Run with NO authentication (ignores "
                          "molbuilder.json's auth/TLS).  Loopback hosts "
                          "only."),
    ]):
        f = opt(f)
    return f


#: Seconds a TLS handshake may take before the connection is dropped.
#: Generous for a real client on a slow link; fatal to one that never speaks.
HANDSHAKE_TIMEOUT_S = 10.0


def _harden_tls_accept_loop() -> None:
    """Take the TLS handshake OFF the accept loop, for every TLS server here.

    **The outage this exists for.** `socketserver.TCPServer.get_request` is
    ``return self.socket.accept()``, and under TLS that socket is an
    ``ssl.SSLSocket`` whose ``accept()`` also performs the HANDSHAKE -- inside
    the accept loop.  A client that completes the TCP connection and then says
    nothing holds that call open with no timeout, and nobody else is ever
    accepted.

    Measured on the 8888 dev server, 2026-09-05: up 8h50m on **7 seconds of
    CPU**, 52 connections queued and never accepted, and its own request log
    silent for seven hours.  ``SIGUSR1`` (`faulthandler`, registered in
    ``cmd_serve``) put the main thread in ``ssl.py:do_handshake``.  The
    connections holding it were internet scanners; the server binds ``0.0.0.0``.

    **Authentication cannot reach this.**  The handshake precedes every byte of
    HTTP, so no request exists, no route runs, and `web/rate_limit.py`'s IP
    blocklist -- a ``before_request`` hook -- never sees the connection.  One
    TCP connection, no credentials, whole server.

    So ``get_request`` accepts a RAW socket with a deadline on it, and
    ``finish_request`` -- which ``ThreadingMixIn`` runs in the WORKER thread --
    does the TLS wrap.  A silent client now costs one thread for
    ``HANDSHAKE_TIMEOUT_S`` and costs the accept loop nothing.

    Bounding the handshake *in place* is not enough: it turns an unbounded
    hang into an N x timeout stall, because the loop still waits for each
    silent client in turn.

    Patched onto Werkzeug's server CLASS rather than replacing ``app.run``,
    because ``app.run`` is the seam the TLS tests capture
    (``capture_flask_run``).
    """
    import socket as _socket
    import ssl as _ssl

    from werkzeug.serving import ThreadedWSGIServer

    if getattr(ThreadedWSGIServer, "_molbuilder_tls_hardened", False):
        return

    def get_request(self):
        if not isinstance(self.socket, _ssl.SSLSocket):
            return self.socket.accept()          # plain HTTP: unchanged
        # The RAW accept.  SSLSocket.accept would wrap-and-handshake here.
        raw, addr = _socket.socket.accept(self.socket)
        raw.settimeout(HANDSHAKE_TIMEOUT_S)
        return raw, addr

    def finish_request(self, request, client_address):
        listener = self.socket
        if not isinstance(listener, _ssl.SSLSocket):
            self.RequestHandlerClass(request, client_address, self)
            return
        try:
            conn = listener.context.wrap_socket(
                request, server_side=True, do_handshake_on_connect=True,
                suppress_ragged_eofs=listener.suppress_ragged_eofs)
        except OSError:
            return          # timed out, or spoke something that is not TLS
        try:
            conn.settimeout(None)      # the REQUEST is blocking, as it was
            self.RequestHandlerClass(conn, client_address, self)
        finally:
            # `wrap_socket` DETACHES the raw socket, so socketserver's own
            # `shutdown_request(request)` no longer owns the fd.  Close ours.
            try:
                conn.shutdown(_socket.SHUT_WR)
            except OSError:
                pass
            conn.close()

    ThreadedWSGIServer.get_request = get_request
    ThreadedWSGIServer.finish_request = finish_request
    ThreadedWSGIServer._molbuilder_tls_hardened = True


@serve_group.command("foreground",
                     short_help="the terminal-bound run (dev): supervisor "
                                "+ child in this shell, Ctrl-C to stop")
@_serve_flags
@click.option("--debug", is_flag=True)
@click.option("--supervise/--no-supervise", default=True, show_default=True,
              help="Run under a parent that can restart the server in place.  "
                   "This is what makes the admin Reload button exist; without "
                   "it that route is absent, because nothing would bring the "
                   "server back.  Turn it OFF when something else already owns "
                   "restarts (systemd, Docker, gunicorn) -- a supervisor inside "
                   "one of those is a second answer to a question already "
                   "answered.  --debug turns it off on its own.")
def cmd_serve(host, port, debug, cert, key, allow_insecure_binding, no_auth,
              supervise):
    """Run the server in THIS terminal -- the development mode."""
    # WHERE THE TREE IS, before anything starts.  The server is the surface a
    # person puts calculations INTO, so it must not be the one surface that
    # leaves them guessing which tree they are filling (user, 2026-09-12).
    # Echoed in the parent, before the supervisor fork, so it appears once.
    from .projects import projects_root_with_source
    click.echo(f"molbuilder serve: {projects_root_with_source().describe()}")
    # AND WHAT IS WRONG WITH THE CONFIG IT JUST READ: a `molbuilder.json` that
    # ARRIVED loose (copied from another machine, restored from a backup,
    # unpacked without modes) carries its `tls.key` path and provider
    # credentials, and § 2.1b exists for exactly the cases no writer can
    # control.  To stderr, so it reaches a person without entering piped
    # output.  ONCE: this function runs in the supervisor and again in the
    # child it re-execs (SUPERVISED_ENV=1).
    if os.environ.get(SUPERVISED_ENV) != "1":
        from .placement import machine_config_warnings
        for _warning in machine_config_warnings():
            click.echo(_warning, err=True)

    # NO `web.app` IMPORT ABOVE THE PARENT BRANCH: the supervisor's whole
    # value is that a child which fails to import leaves the parent alive to
    # be fixed and reloaded, and a parent that imported the same broken module
    # first dies with it.  The import happens in the child, below.

    # --debug hands the process tree to Werkzeug's reloader, which forks its
    # own child and respawns it on ANY exit -- including the sentinel the
    # reload route uses to ask for a fresh server.  The request would never
    # reach our supervisor, so the two cannot both be in charge.  Debug is the
    # single-process, restart-it-yourself mode; say so rather than starting a
    # supervisor whose button would quietly not work.
    if supervise and debug:
        supervise = False
        click.echo("molbuilder: --debug owns the process tree, so this server "
                   "runs unsupervised and the Reload button is absent.",
                   err=True)

    # THE PARENT BRANCH, and it returns without importing the app: when
    # supervision is on and this process is not already the child, this process
    # becomes the supervisor and nothing else here runs.
    if supervise and os.environ.get(SUPERVISED_ENV) != "1":
        raise SystemExit(_supervise_forever())

    # From here down we ARE the server -- either the supervised child or an
    # unsupervised run -- so importing the app is what we are for.

    # THE STACK-DUMP HOOK (deployment.md 1.0c).  `kill -USR1 <this pid>` appends every thread's
    # stack to the stacks log, so the next hang is diagnosed from a file
    # instead of theorized from thread counts.  Registered before the app
    # import; the handle is kept for the life of the process.
    try:
        import faulthandler
        import signal as _signal
        from .config_dir import ensure_private_dir, serve_stacks_log
        from .serve_daemon import open_private
        _sp = serve_stacks_log(port)
        # 0700 around it and 0600 on it, through the same doors the supervisor
        # uses: the file holds thread stacks of a process carrying a
        # provider's `client_secret` (`configuration.md` § 3.1), and under
        # --no-supervise/--debug no LogRoll runs to tighten the directory.
        ensure_private_dir(_sp.parent, tighten=True)
        globals()["_STACKS_FH"] = open_private(_sp, "a")
        faulthandler.register(_signal.SIGUSR1, file=globals()["_STACKS_FH"],
                              all_threads=True)
    except (OSError, ValueError, AttributeError):
        pass          # a box without SIGUSR1 or a read-only home still serves

    # THE CHECKOUT THIS SERVER RUNS, said where `serve status` and `envs
    # doctor` read it (`ops/deployment.md` § 1.0a) -- written at every start,
    # a restart included, so it names the code this process loaded.
    try:
        from . import repo_root
        from .serve_daemon import write_checkout
        write_checkout(port, repo_root())
    except OSError:
        pass          # a read-only runtime folder still serves

    from .web.app import create_app

    # THE SAME PREFLIGHT `serve start` RUNS BEFORE IT DETACHES.
    ssl_ctx = _refuse_an_unsafe_bind(host, cert, key,
                                     allow_insecure_binding, no_auth)

    if no_auth:
        # create_app(config={}) is the supported no-auth seam (see
        # web/app.py:create_app): the app's sections -- auth, admin,
        # rate_limit -- come from `{}` (no providers -> no login); the
        # projects root and the env names are still the machine config's.
        app = create_app(config={})
        # THIS PROCESS'S PORT, on the Flask app rather than through
        # `create_app(config=)` -- that argument is the RUNTIME config
        # dict and `{}` there is load-bearing.  `web.app.serve_port`
        # reads this; parsing it back out of `Host:` would give the wrong
        # answer behind a proxy.
        app.config["MOLBUILDER_SERVE_PORT"] = port
        click.echo(
            f"molbuilder web UI (NO AUTH -- loopback only) starting at "
            f"http://{_url_host(host)}:{port}", err=True)
        app.run(host=host, port=port, debug=debug, ssl_context=None)
        return

    scheme  = "https" if ssl_ctx else "http"
    app = create_app()
    # This process's port -- see `web.app.serve_port`.
    app.config["MOLBUILDER_SERVE_PORT"] = port
    click.echo(f"molbuilder web UI starting at "
               f"{scheme}://{_url_host(host)}:{port}", err=True)
    _print_oauth_redirect_hint_if_auth_on(scheme, host, port)
    if ssl_ctx is not None:
        _harden_tls_accept_loop()
    app.run(host=host, port=port, debug=debug, ssl_context=ssl_ctx)


@serve_group.command("start",
                     short_help="run the server in the BACKGROUND: "
                                "detached, logged with rotation, "
                                "addressable by stop/restart/status")
@_serve_flags
@click.option("--log-max-mb", type=int, default=20, show_default=True,
              help="rotate the log past this size; the full file is "
                   "gzipped and archives shift up")
@click.option("--log-keep", type=int, default=5, show_default=True,
              help="how many gzipped archives survive; the oldest is "
                   "deleted")
def cmd_serve_start(host, port, cert, key, allow_insecure_binding, no_auth,
                    log_max_mb, log_keep):
    """Detach, then run the same supervisor+child pair ``foreground``
    runs: pidfile and logs under YOUR OWN home,
    which is what makes every bit of this per-user."""
    from .config_dir import serve_log, serve_pidfile
    from .serve_daemon import daemonize, pid_state, read_pid, supervise
    # SAID HERE TOO, because this verb detaches.  `foreground` prints these
    # where the person is watching; `start` hands the terminal back, and its
    # child's stderr goes into the log -- so a warning emitted only by the child
    # is one nobody reads until they go looking for why sign-in broke.
    from .placement import machine_config_warnings
    for _warning in machine_config_warnings():
        click.echo(_warning, err=True)
    state = pid_state(read_pid(port))
    if state == "ours":
        raise click.ClickException(
            f"already running (pid {read_pid(port)}, port {port}).  "
            f"`{as_typed('serve', 'status', '--port', port)}` to look, "
            f"`{as_typed('serve', 'restart', '--port', port)}` to recycle "
            f"it.")
    # AND IS THE PORT ACTUALLY FREE?  The pidfile answers "is a supervisor of
    # mine there", which is not the same question (`plan.md` § 5n.8).
    #
    # `kill -9` of a supervisor leaves the server CHILD reparented and still
    # holding the port -- the child has no PDEATHSIG, and the supervisor's
    # cleanup never ran, so the pidfile reads "dead" -- and a child that
    # cannot bind fails in the log AFTER `daemonize()`, where nothing reaches
    # the terminal.
    #
    # Checked here because this is the last moment anything reaches them --
    # the same reason the notebook's clash warning is printed just below.
    # A REFUSAL rather than a warning: a web server that cannot bind has
    # nothing left to do, unlike a notebook whose server is still useful.
    # AND WILL THE CHILD EVEN AGREE TO SERVE THIS BIND?  Same reason as the
    # port check below: every refusal in
    # `cmd_serve` is raised in the CHILD, which runs after `daemonize()`, so
    # without this the terminal reads "starting in the background ... then:
    # molbuilder serve status" at exit 0 while the server never came up
    # (measured 2026-09-21, `--host 0.0.0.0` with no TLS).
    _refuse_an_unsafe_bind(host, cert, key, allow_insecure_binding, no_auth)
    _held = _port_in_use(host, port)
    if _held is not None:
        import errno as _errno
        if _held.errno == _errno.EADDRINUSE:
            raise click.ClickException(
                f"port {port} is already in use on {host}, and no supervisor "
                f"of yours holds it ({_held}).\n"
                f"  Most likely an orphaned server child -- `kill -9` of a "
                f"supervisor leaves one running, because the child has no "
                f"PDEATHSIG and the pidfile is removed.\n"
                f"  Find it with `ss -ltnp | grep :{port}` and stop it, or "
                f"start on another port.")
        # NOT "in use" -- SOMETHING ELSE.  Most often the host is not an
        # address on this machine (EADDRNOTAVAIL), and the orphan advice
        # above would send somebody hunting a process that does not exist.
        raise click.ClickException(
            f"cannot bind {host}:{port} ({_held}).\n"
            f"  The port is not reported busy; the address itself is the "
            f"problem.  `--host` must name an interface this machine has -- "
            f"`ip -br addr` lists them -- or 0.0.0.0 (IPv4) or :: (both) "
            f"for all of them.")
    # AND CAN ITS PIDFILE BE WRITTEN?  The supervisor writes it after
    # `daemonize()`, where a directory that cannot be made -- an
    # `XDG_RUNTIME_DIR` carried in from the node you logged in to -- ends the
    # server unseen.  Made here, refused here (`configuration.md` § 2.1d).
    from .config_dir import RuntimeDirError, ensure_runtime_dir
    try:
        ensure_runtime_dir()
    except RuntimeDirError as exc:
        raise click.ClickException(str(exc)) from None
    # NO `--no-supervise`: the environment the supervisor starts it with
    # (`reload_protocol.server_environment`) marks it supervised, which is
    # what makes it the server rather than another supervisor -- and its
    # command line then does not name a mode it is not in.
    child = [sys.executable, "-m", MODULE, "serve", "foreground",
             "--host", host, "--port", str(port)]
    if cert:
        child += ["--cert", cert]
    if key:
        child += ["--key", key]
    if allow_insecure_binding:
        child += ["--allow-insecure-binding"]
    if no_auth:
        child += ["--no-auth"]
    click.echo(f"molbuilder serve: starting in the background on port "
               f"{port}")
    from .projects import projects_root_with_source
    click.echo(f"  {projects_root_with_source().describe()}")
    click.echo(f"  log:     {serve_log(port)}  (cap {log_max_mb} MB, "
               f"keep {log_keep} archives)")
    click.echo(f"  pidfile: {serve_pidfile(port)}")
    click.echo("  then:    " + as_typed("serve", "status"))
    _logout = _runtime_dir_dies_at_logout()
    if _logout:
        click.echo(_logout, err=True)
    # THE NOTEBOOK'S COMMAND LINE, built here and handed over -- the
    # supervisor holds a list of strings and imports nothing of the
    # application (docs/web/jupyter.md § 3.4).  Nothing starts yet: the tab
    # or `molbuilder jupyter start` asks for it.  It listens on 127.0.0.1 and
    # the browser reaches it through this server (`jupyter.md` § 2), so it
    # takes no address and no certificate of this one's.
    from .jupyter import port_clash, shepherd_argv
    notebook = shepherd_argv(port)
    # SAY IT BEFORE DETACHING.  This is the last moment anything reaches the
    # terminal, and a clash is knowable now (`jupyter.port_clash`).  A
    # WARNING, not a refusal: the web server on this port is perfectly
    # startable, and only its notebook is doomed -- refusing the whole verb
    # would be deciding for somebody who may not want a notebook at all.
    _clash = port_clash(port)
    if _clash:
        click.echo(f"  NOTE:    {_clash}", err=True)
    daemonize()
    # from here we are the detached supervisor; nothing prints to the
    # terminal again -- the roll owns every later byte
    raise SystemExit(supervise(
        port, child, host=host,
        log_max_bytes=log_max_mb * 1024 * 1024, log_keep=log_keep,
        jupyter_argv=notebook))


# --------------------------------------------------------------------- #
#  jupyter -- the notebook tab's process, from a terminal                 #
# --------------------------------------------------------------------- #

@cli.group("jupyter", short_help="the notebook server behind the JupyterNB tab")
def jupyter_group():
    """Start, stop and inspect the notebook server.

    **The tab's buttons do the same thing through the same door**, so a
    notebook that will not start is debuggable without a browser --
    the same reason ``serve`` has these verbs.

    The server is parented to the molbuilder SUPERVISOR, not to the web
    server, so a code reload does not destroy notebook state and
    ``serve stop`` takes the notebook with it, and Jupyter's own cleanup
    takes the kernels with that.  These verbs
    signal that supervisor; without one (``serve foreground``,
    `--no-supervise`) there is nobody to hold the notebook and they say so.
    """


#: What a supervisor that PREDATES the notebook feature cannot do, and the
#: only thing that gives it the ability.  A supervisor survives a code reload
#: by design (`jupyter.md` § 3.4), so this is an ordinary state on a machine
#: that has been running molbuilder since before the feature landed.
_PREDATES_NOTE = (
    "  If the notebook does not come up, this supervisor may PREDATE the\n"
    "  notebook feature -- it survives a code reload, so\n"
    f"  `{as_typed('serve', 'stop')}` then\n"
    f"  `{as_typed('serve', 'start')}` is what gives it\n"
    f"  one.  `{as_typed('serve', 'status')}` names the server log, which\n"
    "  says `notebook: not configured for this server` in that case.")


def _port_in_use(host: str, port: int):
    """``None`` when the bind would succeed, else the ``OSError`` saying why.

    A bind test on the address the CHILD will use, so the answer is the
    child's: a wildcard bind and a loopback bind fail differently, and
    guessing from `127.0.0.1` would pass a port held on another interface.

    **It returns the error, not a sentence**, because "cannot bind" has more
    than one cause and the caller has to tell them apart: a host that is not
    an address on this machine (EADDRNOTAVAIL) is not a port in use.

    The family is the server's own, asked of the rule it binds by
    (werkzeug's `select_address_family`), so the check binds as the child
    will.
    """
    import socket
    from werkzeug.serving import select_address_family
    family = select_address_family(host, port)
    try:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
        return None
    except OSError as exc:
        return exc


def _runtime_dir_dies_at_logout() -> str:
    """``""``, or a sentence about a daemon that will become unaddressable.

    `runtime_dir()` is ``$XDG_RUNTIME_DIR/molbuilder`` when that variable is
    set, and its own docstring already names the tension: that directory is
    *"cleared when the session ends, which is right for a pidfile and wrong
    for anything meant to outlive a logout."*  `serve start` DETACHES, so it
    is by definition meant to outlive the terminal.

    What happens without this: log out of your last session and logind
    removes the directory.  The daemon and its notebook keep running -- both
    are `setsid`-detached -- but every verb loses its address.  `serve
    status` says nothing is running, `serve stop` says there is no pidfile,
    and the tab shows the no-supervisor state while a notebook with live
    kernels is up.  Reconciliation cannot find them either: it reads the
    pidfile that is gone.  The kernels can then only be killed by hand,
    which on a GPU box holds a device (`plan.md` § 5n.8).

    Quiet when lingering is on, because then the directory survives and
    there is nothing to say.  Quiet too when `loginctl` is absent -- a
    machine without logind is not the case this warns about.
    """
    import os
    import subprocess
    from .config_dir import session_runtime_dir
    rt = session_runtime_dir()
    if rt is None:
        return ""                       # not session-scoped; nothing to say
    try:
        out = subprocess.run(
            ["loginctl", "show-user", str(os.getuid()), "-p", "Linger"],
            capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ""                       # no logind: not this case
    if "Linger=yes" in out:
        return ""
    return (f"note: the pidfile lives under {rt}, which your session manager "
            f"removes at your LAST logout.\n"
            f"  The server and its notebook keep running, but every verb "
            f"loses its address -- `serve status` will say nothing is "
            f"running while kernels are still up.\n"
            f"  `loginctl enable-linger` keeps the directory, or set "
            f"XDG_RUNTIME_DIR to somewhere that outlives the session.")


def _jupyter_signal(port: int, verb: str) -> None:
    """Ask the supervisor.  Verified before signalled, like `serve` does.

    **A DELIVERED SIGNAL IS NOT A DONE DEED.**  `signal_supervisor` answers
    for the delivery; the handler runs in another process and, if that
    supervisor holds no notebook argv, writes *"notebook: not configured for
    this server"* into the SERVE log and returns.  So a start is followed by
    :data:`_PREDATES_NOTE`, which says where that is written (`plan.md`
    § 5n.8).

    A START reads molbuilder.json first, as the notebook's shepherd will
    (`jupyter.ask_start`): a broken file is refused here, `Error: ...`
    (`cli.main`), not in a log after the signal.
    """
    from .jupyter import ask_start, ask_stop
    ok, msg = (ask_start if verb == "start" else ask_stop)(port)
    if not ok:
        raise click.ClickException(
            f"cannot {verb} the notebook: {msg}.\n"
            f"  The notebook server is held by the server's supervisor; "
            f"start one with `{as_typed('serve', 'start', '--port', port)}`.")
    click.echo(f"asked the supervisor to {verb} the notebook: {msg}")
    if verb == "start":
        click.echo(_PREDATES_NOTE, err=True)


@jupyter_group.command("start", short_help="start the notebook server")
@_serve_port_flag
def cmd_jupyter_start(port):
    """Ask the supervisor to start the notebook server (idempotent)."""
    _jupyter_signal(port, "start")
    click.echo("  then:  " + as_typed("jupyter", "status", "--port", port))


@jupyter_group.command("stop", short_help="stop the notebook server; its kernels go with it")
@_serve_port_flag
def cmd_jupyter_stop(port):
    """Stop the notebook server AND its kernels.

    The stop takes the shepherd's process group, which is the shepherd, the
    manager's `run` and jupyter-server.  The kernels go because the SERVER
    goes -- Jupyter collects its own.
    """
    _jupyter_signal(port, "stop")


@jupyter_group.command("restart", short_help="stop it, then start it again")
@_serve_port_flag
def cmd_jupyter_restart(port):
    """Stop and start.  **Every kernel dies** -- a notebook's variables are in
    the kernel, so this is not the harmless verb `serve restart` is.

    WAITS FOR THE STOP TO LAND before asking for the start: a start that
    arrives while the old shepherd is still alive is answered "already
    running", and the stop then leaves nothing running.
    """
    import time as _time
    from .jupyter import read_pid, pid_state
    # WAIT ON THE PROCESS, NOT ON ITS PIDFILE.
    #
    # `_on_stop` unlinks the pidfile FIRST and only then begins the
    # `_STOP_GRACE_S` teardown, so the file is gone within milliseconds while
    # the shepherd lives on for that grace; a start signal landing
    # mid-teardown sees the old shepherd and does nothing.
    #
    # The pid read BEFORE the stop is the honest handle: `pid_state` answers
    # "ours" only while that process is alive and really is a shepherd.
    #
    # And molbuilder.json is read BEFORE the stop: the start below reads it,
    # so a broken file refused only there would have stopped a working
    # notebook for a start that cannot happen.
    read_config()
    doomed = read_pid(port)
    _jupyter_signal(port, "stop")
    if doomed is not None:
        # `while/else` would have fired its else-branch when nothing was
        # running at all (empty loop, no break) and announced a stop that
        # had not failed -- so the "was anything there" question is asked
        # once, here, rather than folded into the loop condition.
        deadline = _time.monotonic() + 20.0
        while _time.monotonic() < deadline:
            if pid_state(doomed) != "ours":
                break
            _time.sleep(0.25)
        else:
            click.echo("  the notebook did not stop within 20s; not starting "
                       "a second one.  `"
                       + as_typed("jupyter", "status", "--port", port) + "`")
            return
    _jupyter_signal(port, "start")


@jupyter_group.command("status",
                       short_help="is it up, is it ANSWERING, where")
@_serve_port_filter
def cmd_jupyter_status(port):
    """Two questions, answered separately:
    the failure worth catching is a process that is up and not answering.

    **With no `--port`, every notebook is surveyed** -- the same reason
    `serve status` does.  A notebook is keyed by the
    SERVE port it belongs to, and that number is on disk; defaulting to 8000
    reported *"not running"* to somebody whose notebook was up beside a
    server on another port.
    """
    from .config_dir import jupyter_log
    from .jupyter import status

    if port is None:
        raise SystemExit(_survey_notebooks())

    st = status(port)
    if not st["running"]:
        if st["pid_state"] == "foreign":
            click.echo("not running -- and the pidfile is stale: its pid is "
                       "not a notebook of yours")
        else:
            click.echo("not running")
        click.echo("  start it:  " + as_typed("jupyter", "start", "--port", port))
        # BOTH LOGS, NAMED WHEN IT IS NOT RUNNING -- which is exactly when a
        # person needs them, and they hold DIFFERENT failures.  Everything
        # `_start_jupyter` cannot do (no argv, the log would not open, the
        # spawn raised) is in the SERVE log; everything jupyter-server itself
        # refuses -- a taken port above all -- is in the NOTEBOOK log
        # (`plan.md` § 5n.8).
        from .config_dir import serve_log
        nb_log = jupyter_log(port)
        if nb_log.exists():
            click.echo(f"  last log:  {nb_log}")
        click.echo(f"  and:       {serve_log(port)}  (why a start did not "
                   f"take)")
        click.echo(_PREDATES_NOTE)
        _say_which_notebooks_else(port)
        raise SystemExit(1)
    click.echo(f"running    pid {st['pid']}, port {st['port']}")
    click.echo("answering  " + ("yes" if st["answering"] else
                                "NO -- it is up but not serving; see the log"))
    click.echo(f"log        {jupyter_log(port)}")
    # WHAT IS OPEN: `status` asks Jupyter for its sessions whenever
    # `include_private` is on; the tab shows the same fact (`plan.md` § 5n.8).
    for _nb in (st["open"] or []):
        click.echo(f"open       {_nb.get('path', '?')}"
                   f"   ({_nb.get('state') or 'unknown'})")
    # THE TOKEN IS NOT PRINTED.  It authenticates to a live kernel, which is
    # code execution as this account, and molbuilder never hands it out.
    if st["url"]:
        click.echo(f"url        {st['url']}  (on this machine; the tab "
                   f"reaches it through molbuilder at /jupyter/)")
    raise SystemExit(0 if st["answering"] else 1)


def _live_notebook_ports():
    """The serve ports that have a notebook of ours running."""
    from .config_dir import JUPYTER_PIDFILES, ports_with_pidfile
    from .jupyter import pid_state, read_pid
    return [p for p in ports_with_pidfile(JUPYTER_PIDFILES)
            if pid_state(read_pid(p)) == "ours"]


def _say_which_notebooks_else(missing_port: int) -> None:
    """After a miss on one port, name the notebooks that ARE there."""
    others = [p for p in _live_notebook_ports() if p != missing_port]
    if others:
        click.echo("  but a notebook IS running beside the server on port "
                   + ", ".join(str(p) for p in others)
                   + f" -- `{as_typed('jupyter', 'status')}` with no --port surveys "
                     "them all.")


def _survey_notebooks() -> int:
    """Every notebook with a pidfile, one line each.  Returns the exit code.

    0 when at least one answers, 1 otherwise -- this verb's own two codes,
    not `serve status`'s three, because that is what its single-port path
    already returns and a survey must not invent a third vocabulary.
    """
    from .config_dir import jupyter_log
    from .jupyter import status
    ports = _live_notebook_ports()
    if not ports:
        click.echo("no notebook server is running.")
        click.echo("  start one: molbuilder's `jupyter start --port`, the "
                   "server's port after it (or the JupyterNB tab's button)")
        return 1
    answered = False
    for p in ports:
        st = status(p, include_private=False)
        answered = answered or bool(st["answering"])
        click.echo(f"serve {p:<6} notebook pid {st['pid']:<8} "
                   f"port {st['port']:<6} "
                   f"answering: {'yes' if st['answering'] else 'NO'}   "
                   f"log {jupyter_log(p)}")
    click.echo("  detail on one:")
    for p in ports:
        click.echo("    " + as_typed("jupyter", "status", "--port", p))
    return 0 if answered else 1


@jupyter_group.command(SHEPHERD_VERB, hidden=True)
@click.option("--serve-port", type=int, required=True)
def cmd_jupyter_shepherd(serve_port):
    """NOT FOR PEOPLE -- the process the supervisor launches.

    Hidden because running it by hand gets the parentage wrong: started from a
    shell it is parented to that shell, so `PR_SET_PDEATHSIG` fires when the
    shell exits and the notebook dies with your terminal.  `jupyter start` is
    the verb.
    """
    from .jupyter import run_shepherd
    raise SystemExit(run_shepherd(serve_port))


def _probe_host(bound: "str | None") -> str:
    """Where a server started on ``bound`` is asked, as a URL's host part
    (:func:`_url_host`): the host itself; a wildcard on loopback of its
    family.  ``None`` -- a supervisor that kept no host -- is the default
    bind."""
    loopback = {"0.0.0.0": "127.0.0.1", "::": "::1"}
    return _url_host(loopback.get(bound, bound) if bound
                     else _DEFAULT_SERVE_HOST)


def _probe_health(port: int, *, timeout: float = 5.0):
    """Does the molbuilder on ``port`` ANSWER?  -> ``(bool, one line)``.

    THE SECOND QUESTION (`deployment.md` § 1.0b): the 2026-08-28 wedge was a
    server that was UP and not ANSWERING, and a status conflating the two
    calls that healthy.

    At the host it was started on, as its supervisor kept it
    (`serve_daemon.read_bound_host`, :func:`_probe_host`) -- a server
    bound to one interface does not answer on `127.0.0.1`, and calling it
    wedged would advise restarting a healthy server; the NO line names the
    address asked.  Either scheme,
    verification off -- a cert made for the public name fails on a loopback
    address, and this asks about liveness, not identity
    (`serve_daemon.unverified_ctx` owns that knob).

    One home because the survey and the single-port report must not answer
    this two ways.  The timeout only ever bites on a server that is actually
    wedged: a refused connection returns at once and a live one answers at
    once, so surveying several costs nothing extra unless one of them is the
    case worth waiting for.
    """
    import urllib.error
    import urllib.request

    from .serve_daemon import read_bound_host, unverified_ctx
    address = _probe_host(read_bound_host(port))
    # STRAIGHT TO THE SERVER: a proxy the shell names is for reaching other
    # machines, and one that cannot reach this address -- or answers for it
    # -- would decide the answer about a server it never asked.
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=unverified_ctx()))
    for scheme in ("https", "http"):
        try:
            with opener.open(f"{scheme}://{address}:{port}/api/health",
                             timeout=timeout):
                return True, f"yes ({scheme}, /api/health)"
        except urllib.error.HTTPError:
            return True, (f"yes ({scheme}; /api/health refused, which is "
                          f"still an answer)")
        except (urllib.error.URLError, OSError, TimeoutError):
            continue
    return False, (f"NO -- /api/health at {address}:{port} gave nothing "
                   f"within {timeout:g}s")


def _note_wedge(port: int, pid: int, said: str) -> None:
    """Append the detection to the server's own log.

    The log is the record of concerns and detections (`deployment.md`
    § 1.0c, user ruling 2026-08-28) -- a wedge belongs there too, not only in
    whichever terminal happened to ask.  A one-line append beside the
    daemon's own writes; the rare rotation race can cost this line at worst,
    never a daemon byte.  ``said`` is the status's own answering line.
    """
    from .config_dir import ensure_private_dir, serve_log
    try:
        # The same doors the daemon uses: `status` may be the FIRST writer, on
        # a box where the server has never started (I5) -- its line too.
        from .serve_daemon import event_line, open_private
        ensure_private_dir(serve_log(port).parent, tighten=True)
        with open_private(serve_log(port), "ab") as fh:
            fh.write(event_line(
                "status", f"DETECTED: process up (pid {pid}), "
                          f"answering: {said}"))
    except OSError:
        pass                     # the terminal report above still stands


@serve_group.command("status", short_help="is it up, is it ANSWERING, where")
@_serve_port_filter
def cmd_serve_status(port):
    """Two questions, answered separately: the
    2026-08-28 wedge was a server that was UP and not ANSWERING, and a
    status that conflates the two calls that healthy.

    **With no `--port`, every server is surveyed.**  The port is on disk --
    `runtime_dir()` holds one `serve-<port>.pid` per server -- so a status
    that has to be told which port can only ever confirm a guess.
    """
    from .config_dir import serve_log, serve_pidfile
    from .serve_daemon import (nothing_named, pid_state, read_bound_host,
                               read_pid)

    if port is None:
        raise SystemExit(_survey())

    pid = read_pid(port)
    state = pid_state(pid)
    if state == "dead":
        if pid is not None:
            click.echo(f"not running -- stale pidfile at {serve_pidfile(port)} "
                       f"(pid {pid} is gone)")
        else:
            click.echo(nothing_named(serve_pidfile(port)))
        _say_where_else(port)
        raise SystemExit(3)
    if state == "foreign":
        click.echo(f"pidfile names pid {pid}, which is NOT your molbuilder "
                   f"serve -- stale file, recycled pid.  Nothing to act on.")
        _say_where_else(port)
        raise SystemExit(3)
    click.echo(f"process:   up (supervisor pid {pid})")
    click.echo(f"log:       {serve_log(port)}")
    from .serve_daemon import read_checkout
    click.echo(f"checkout:  {read_checkout(port) or 'not recorded'}")
    ok, said = _probe_health(port)
    click.echo(f"answering: {said}")
    if not ok and read_bound_host(port) is None:
        # A SUPERVISOR AN OLDER MOLBUILDER STARTED kept no host, so it is
        # asked at the default bind -- the wrong place for a server started
        # on another (`deployment.md` § 1.0b).
        click.echo("  NOTE: this supervisor kept no host, so it was asked at "
                   f"{_DEFAULT_SERVE_HOST}; "
                   f"`{as_typed('serve', 'stop', '--port', port)}` then "
                   f"`{as_typed('serve', 'start', '--port', port)}` records "
                   f"it.")
    # A SUPERSET OF THE SURVEY ROW THAT SENT YOU HERE.  The survey prints
    # `notebook: yes|no` and the port-clash note and then says "detail on
    # one: ... --port <port>" (`plan.md` § 5n.8).
    from .jupyter import pid_state as nb_state, port_clash
    from .jupyter import read_pid as nb_pid
    nb_up = nb_state(nb_pid(port)) == "ours"
    click.echo(f"notebook:  {'running' if nb_up else 'not running'}"
               f"   ({as_typed('jupyter', 'status', '--port', port)})")
    clash = port_clash(port)
    if clash:
        click.echo(f"  NOTE: {clash}")
    if ok:
        return
    click.echo("  `kill -USR1` the child pid and read the stacks log, or "
               f"`{as_typed('serve', 'restart', '--port', port)}`.")
    _note_wedge(port, pid, said)
    raise SystemExit(4)


def _say_where_else(missing_port: int) -> None:
    """After a miss on one port, name the servers that ARE there.

    The whole of J14 in one line: being told *"not running"* while another
    molbuilder serves happily two ports away is the answer that sends a
    person looking for a bug in the server.
    """
    from .serve_daemon import running_ports
    others = [p for p in running_ports() if p != missing_port]
    if others:
        click.echo("  but a molbuilder IS running on port "
                   + ", ".join(str(p) for p in others)
                   + f" -- `{as_typed('serve', 'status')}` with no --port surveys "
                     "them all.")


def _survey() -> int:
    """Every server with a pidfile, one line each.  Returns the exit code.

    0 when at least one answers, 4 when some are up and none answer, 3 when
    there is nothing to report -- the same three codes the single-port path
    uses, so a script does not have to learn a second vocabulary.
    """
    from .config_dir import ports_with_pidfile
    from .serve_daemon import pid_state, read_pid

    rows, stale = [], []
    for p in ports_with_pidfile():
        pid = read_pid(p)
        if pid_state(pid) == "ours":
            rows.append((p, pid))
        else:
            stale.append(p)

    if not rows:
        click.echo("no molbuilder server is running.")
        if stale:
            click.echo("  stale pidfile(s) for port "
                       + ", ".join(str(p) for p in stale)
                       + " -- the process is gone; nothing to act on.")
        # SAY WHAT THIS CANNOT SEE.  `serve foreground` writes no pidfile, so
        # an empty survey is "nothing left a record", which is not the same
        # sentence as "nothing is running".
        click.echo("  (a `serve foreground` writes no pidfile and cannot "
                   "appear here.)")
        return 3

    answered = False
    for p, pid in rows:
        ok, said = _probe_health(p)
        answered = answered or ok
        # THE LOG IS THE RECORD, whichever form was typed.  `_note_wedge`
        # states the rule (`deployment.md` § 1.0c, user ruling 2026-08-28):
        # a detection belongs in the log "not only in whichever terminal
        # happened to ask".
        if not ok:
            _note_wedge(p, pid, said)
        # THE PID ONLY, no HTTP: the survey's question is "what is
        # running", and `jupyter status --port N` is the verb that asks a
        # notebook whether it ANSWERS.
        from .jupyter import pid_state as nb_state, port_clash
        from .jupyter import read_pid as nb_pid
        nb = "yes" if nb_state(nb_pid(p)) == "ours" else "no"
        click.echo(f"port {p:<6} pid {pid:<8} answering: {said}"
                   f"   notebook: {nb}")
        # The survey is where somebody looks when a notebook will not start.
        clash = port_clash(p)
        if clash:
            click.echo(f"  NOTE: {clash}")
    if stale:
        click.echo("stale pidfile(s) for port "
                   + ", ".join(str(p) for p in stale) + ".")
    click.echo("  detail on one:")
    for p, _pid in rows:
        click.echo("    " + as_typed("serve", "status", "--port", p))
    return 0 if answered else 4


@serve_group.command("restart", short_help="recycle the server in place")
@_serve_port_flag
def cmd_serve_restart(port):
    """Signal the supervisor to recycle the child -- the Reload button's
    effect, workable from a script, and workable when the child is HUNG
    and the button's route cannot answer.

    READS molbuilder.json FIRST, as the fresh child will: a child that cannot
    read it exits nonzero and the supervisor does not respawn it, so
    a restart over a broken file would leave no server.  The refusal comes
    here, `Error: ...` (`cli.main`), and the running server is left alone."""
    import signal as _signal
    from .serve_daemon import signal_supervisor
    read_config()
    ok, msg = signal_supervisor(port, _signal.SIGHUP)
    click.echo(("restarting: " if ok else "") + msg)
    raise SystemExit(0 if ok else 1)


@serve_group.command("stop", short_help="bring the background server down")
@_serve_port_flag
def cmd_serve_stop(port):
    import signal as _signal
    from .serve_daemon import signal_supervisor
    ok, msg = signal_supervisor(port, _signal.SIGTERM)
    click.echo(("stopping: " if ok else "") + msg)
    raise SystemExit(0 if ok else 1)


@cli.group("checkpoint",
           short_help="save a calculation folder so you can come back to it")
def cmd_checkpoint():
    """Save the state of a calculation folder, and come back to it.

    A **state** is a saved snapshot of the whole folder: it has an id, a note
    you wrote, and the state it came from.  A **tag** is a name you give a
    state so you can find it again.  That is the whole vocabulary.

    \b
        molbuilder checkpoint init
        molbuilder checkpoint save -m "stage 1 converged, 41 steps"
        molbuilder checkpoint list
        molbuilder checkpoint tag stage1-good -m "geometry I trust"
        molbuilder checkpoint restore 4f9ca71

    Going back to a state and saving from it is how you branch: the new state's
    parent is the one you restored, both attempts stay listed, and neither can
    shadow the other.  There is no branch verb because there is nothing to
    declare.

    \b
    ONE RULE FOR YOU: use these verbs, not bare git.  The folder IS a git
    repository, but git alone sees only half of it -- the big files live in a
    side archive it is told to ignore -- so `git checkout` leaves the folder in
    a state no save ever produced.
    """


def _resolve_repo_path(path: Optional[str]) -> str:
    """Resolve the ``--path`` option / cwd default to an absolute dir."""
    if path is None:
        return str(Path.cwd().resolve())
    p = Path(path).expanduser().resolve()
    if not p.is_dir():
        click.echo(f"Error: {p} is not a directory", err=True)
        sys.exit(2)
    return str(p)


def _repo_or_exit(path):
    from molbuilder.checkpoint import Repo
    repo = Repo(_resolve_repo_path(path))
    if not repo.initialized:
        click.echo(f"Error: {repo.path} is not a checkpoint folder.  "
                   f"Run `{as_typed('checkpoint', 'init')}` first.", err=True)
        sys.exit(2)
    return repo


_PATH_OPT = click.option("-p", "--path", default=None, type=click.Path(),
                         help="The calculation folder.  Default: cwd.")


@cmd_checkpoint.command("init",
                      short_help="make this folder a checkpoint folder")
@click.option("--engine", default=None,
              help="Engine hint, so families that are always large skip the "
                   "size check (siesta, pyscf).  Omit and every file is "
                   "measured, which is always correct and merely slower.")
@click.option("-m", "--note", default=None,
              help="The note for the first state.")
@click.option("--calculation", default=None,
              help="Which calculation this folder's history belongs to.  "
                   "Default: the folder's name.  Written verbatim into every "
                   "state, so a name needing repair is refused.")
@_PATH_OPT
def cmd_checkpoint_init(engine, note, calculation, path):
    """Make this folder a checkpoint folder and save its first state.

    One repository per calculation.  A folder inside a calculation's folder
    is refused: that calculation's history covers it.  A folder whose
    subdirectories are working
    dirs is accepted only when this folder carries its description --
    task.json -- because without one,
    several independent calculations would share a history and rewind together.
    """
    from molbuilder.checkpoint import (
        Repo, CheckpointError, InputError)
    repo = Repo(_resolve_repo_path(path))
    already = repo.initialized
    # `init` IS THE REPAIR VERB, so it is called on an initialised folder too:
    # a folder somebody `git init`-ed by hand needs a *name* before it can be
    # saved (L3), and `save` tells people to run exactly this command.  A
    # remedy that no-ops reads as "I tried that, it is still broken", and the
    # verbs stop covering the work (§ 2.0).
    try:
        # The note when one is given -- else the owner's default
        # (`Repo.init`).
        state = repo.init(engine=engine, calculation=calculation,
                          **({"note": note} if note else {}))
    # Exit 2 for what the person running the command fixes -- the folder
    # holds several calculations or lies inside one, the name needs repair,
    # the note is blank.  Exit 1 is kept for a fault, so a script can tell
    # "my input was wrong" from "the machine is broken".
    except InputError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(2)
    except CheckpointError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    if already:
        where = f"standing at {state.short}" if state else "no states yet"
        click.echo(f"{repo.path}: already a checkpoint folder ({where})")
        click.echo(f"  calculation  {repo.calculation()}")
        return
    click.echo(f"initialised {repo.path}")
    click.echo(f"  calculation  {state.calculation}")
    click.echo(f"  {state.short}  {state.note}")


@cmd_checkpoint.command("save",
                      short_help="save the folder as a new state")
@click.option("-m", "--note", required=True,
              help="What happened, and what you were about to do.  Required: "
                   "it is the only thing that answers the question you bring "
                   "to a history a month later.")
@_PATH_OPT
def cmd_checkpoint_save(note, path):
    """Save the whole folder as a new state.

    The new state's parent is wherever the folder currently stands, so saving
    after a restore forks -- and both attempts stay listed.
    """
    from molbuilder.checkpoint import CheckpointError, InputError
    repo = _repo_or_exit(path)
    # Say what is happening before it happens.  A save checksums every big file
    # to name the archive, so a folder with a few gigabytes of density matrices
    # pauses here -- and a pause nobody explained reads as a hang.
    click.echo("checking the folder and checksumming its large files…", err=True)
    try:
        state = repo.save(note)
    # Exit 2, the same split `init` draws: this is the person's input, and the
    # message names what fixes it.  Exit 1 is what a script reads as "the
    # machine is broken".
    except InputError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(2)
    except CheckpointError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    if state is None:
        click.echo("nothing changed since the state this folder stands at.")
        return
    click.echo(f"saved {state.short}  {state.note}")


@cmd_checkpoint.command("list", short_help="the states you have saved")
@click.option("-n", "--limit", default=None, type=int,
              help="Show only the newest N.")
@click.option("--check", is_flag=True,
              help="Compare file CONTENT rather than size and timestamp.  "
                   "Slower on large folders, and only worth it when you want "
                   "certainty right now -- a save or a restore always checks "
                   "content regardless.")
@_PATH_OPT
def cmd_checkpoint_list(limit, check, path):
    """Every state, newest first, with the state each came from.

    Two states sharing a parent are alternatives from the same point -- that is
    what a fork looks like here, and nothing had to be named for it.
    """
    from molbuilder.checkpoint import CheckpointError
    repo = _repo_or_exit(path)
    states = repo.states(limit=limit)
    if not states:
        click.echo("no states saved yet.")
        return
    if check:
        # Say what is happening before it happens.  --check reads every large
        # file end to end, and a pause nobody explained reads as a hang.
        click.echo("comparing file content…", err=True)
    # One call answers both questions: `status` has to read where the folder
    # stands in order to say what is unsaved.
    #
    # AND IT IS THE ONE CALL HERE THAT CAN FAIL.  It reads the standing state's
    # MANIFEST, and a lost or tampered archive is *named* rather than absorbed
    # (I2b).
    #
    # The STATES are unaffected by that damage and are exactly what somebody
    # recovering needs to read, so they are printed either way and the damage
    # is reported after them.  `standing_at` is asked separately because it
    # reads only the commit, never the archive.
    status, damage = None, None
    try:
        status = repo.status(deep=check)
        here = status.standing_at
    except CheckpointError as e:
        damage, here = str(e), repo.standing_at()
    for state in states:
        mark = "->" if here and state.id == here.id else "  "
        parent = state.parent_short or "-"
        tags = f"  [{', '.join(state.tags)}]" if state.tags else ""
        click.echo(f"{mark} {state.short}  {state.note}{tags}")
        click.echo(f"      {state.at}   from {parent}")
    if here:
        click.echo(f"\n-> is where this folder stands ({here.short}).")
    if damage:
        # Named where it was found (I2b), with the history above it intact and
        # readable.  Exit 1, not 2: this is the machine, not the person's input.
        click.echo(f"\nError: {damage}", err=True)
        sys.exit(1)
    if not status.clean:
        click.echo(f"   {len(status.unsaved())} unsaved change(s) here; "
                   f"`{as_typed('checkpoint', 'save')}` keeps them.")
        for name in status.unsaved():
            click.echo(f"     {name}")
    elif check:
        # Silence after an explicit request for certainty reads as "it did not
        # run".  The whole point of --check is to be told, now.
        click.echo("   nothing unsaved (content compared).")
    else:
        click.echo("   nothing unsaved (by size and timestamp; --check "
                   "compares content).")
    if status.ignore_edited:
        # NOT WHAT THIS MOLBUILDER GENERATES -- edited by hand, or written by
        # one whose classification differed (I2b): the cause is not known
        # here, so it is not said.
        click.echo(f"   note: {GITIGNORE_FILE}'s generated block is not what this "
                   "molbuilder generates (edited, or written by another "
                   "release).  The next save rewrites it from the "
                   "classification.")


@cmd_checkpoint.command("tag", short_help="name a state so you can find it")
@click.argument("name")
@click.option("-m", "--note", required=True,
              help="Why this state is worth returning to.")
@click.option("--at", default=None,
              help="Which state to name.  Default: where the folder stands.")
@_PATH_OPT
def cmd_checkpoint_tag(name, note, at, path):
    """Give a state a name.

    Nothing tags a state on your behalf -- the namespace is yours alone, which
    is what makes your own tags easy to see.
    """
    from molbuilder.checkpoint import CheckpointError, InputError
    repo = _repo_or_exit(path)
    try:
        tag = repo.tag(name, note, at=at)
    except InputError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(2)
    except CheckpointError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    from .checkpoint import short_id
    click.echo(f"tagged {short_id(tag.state)} as {tag.name}")


@cmd_checkpoint.command("restore",
                      short_help="put the folder back to a state")
@click.argument("state")
@click.option("--force", is_flag=True,
              help="Accept the loss of unsaved work without being asked.  For "
                   "scripts; interactively you are asked instead.")
@_PATH_OPT
def cmd_checkpoint_restore(state, force, path):
    """Make the folder equal STATE exactly -- text and big files together.

    STATE is a state id or a tag.

    Anything here that is not saved is named first, and you are asked: at a
    terminal you answer the question, and a script passes --force.  It is lost
    if you go ahead -- checkpointing is not responsible for work you never
    saved, and nothing is stashed or set aside on your behalf.  Files that are
    simply absent from the target are removed without a warning -- they are
    still in the state that holds them.
    """
    from molbuilder.checkpoint import (
        CheckpointError, DirtyWorkingTreeError, InputError)
    repo = _repo_or_exit(path)
    click.echo("verifying the archive, then checking what is unsaved here…",
               err=True)
    try:
        target = repo.restore(state, force=force)
    except DirtyWorkingTreeError as e:
        # A5 IN TWO STEPS, and the order is the rule (§ 7).  The refusals about
        # the target come first; only once they have passed is anything asked,
        # and by then the files are named and in front of the person deciding.
        #
        # Answering yes runs the restore again, which verifies the archive a
        # second time.  That is the honest cost of putting the question last:
        # the check that guards the folder happens immediately before the
        # folder changes, not before a prompt somebody sat reading.  What the
        # second pass does not repeat is the EXPENSIVE half -- `force` is the
        # answer, so it does not re-hash the working tree to re-ask a question
        # this branch has already had answered.
        click.echo(str(e), err=True)
        # THE ONE INTERFACE (`jobset.ask.confirm`): asked at a terminal, No
        # by default -- its yes cannot be taken back, as `jobs stop`'s
        # cannot; no terminal and no --force, nothing is assumed either way,
        # and it says so beside the refusal above (`checkpointing.md` A5).
        from .jobset.ask import confirm
        said = confirm("", question="Go ahead and lose it?", default=False,
                       unanswered="nothing was changed")
        if not said.yes:
            if said.asked:
                click.echo("nothing was changed.")
            else:
                click.echo(said.words, err=True)
            sys.exit(2)
        try:
            target = repo.restore(state, force=True)
        except CheckpointError as e2:
            click.echo(f"Error: {e2}", err=True)
            sys.exit(1)
    except InputError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(2)
    except CheckpointError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    click.echo(f"restored to {target.short}  {target.note}")


@cmd_checkpoint.command("config",
                      short_help="which files are stored where, and why")
@_PATH_OPT
def cmd_checkpoint_config(path):
    """Show the classification this folder is saved under.

    The size limit and the always-large families live in molbuilder.json,
    the engines' scratch in their shipped warm-files.toml -- never in the
    folder, so two folders cannot behave differently for no recorded reason.
    """
    from molbuilder.units import size_words
    repo = _repo_or_exit(path)
    cls = repo.classification()
    limit = int(cls["size_limit_bytes"])
    click.echo(f"calculation   {repo.calculation()}")
    click.echo(f"size limit    {limit} bytes ({size_words(limit)})")
    click.echo("              over it -> the archive; under it -> git")
    always = cls["always_large"]
    if always:
        click.echo("always large  " + ", ".join(always))
        click.echo("              these skip the size check; a hint can make "
                   "a save faster,")
        click.echo("              it can never make it store less")
    else:
        click.echo("always large  (none) -- every file is measured")
    neither = cls["in_neither"]
    click.echo("in neither    " + (", ".join(neither) if neither else "(none)"))
    click.echo("              an engine's scratch, recomputed by every run, "
               "and molbuilder's")
    click.echo("              temporary files, there while a write runs: "
               "never saved,")
    click.echo("              and a restore removes them -- named by the "
               "engines' own")
    click.echo(f"              {WARM_FILES_FILE} and molbuilder's file "
               f"catalogue, not by")
    click.echo("              molbuilder.json")
    click.echo("\nedit molbuilder.json to change the size limit or the "
               "families")


# --------------------------------------------------------------------- #
#  Watch group (live trajectory viewer)                                #
# --------------------------------------------------------------------- #


@cli.group("watch", short_help="live trajectory viewer (Flask + 3Dmol.js)")
def cmd_watch():
    """Live trajectory viewer for SIESTA / PySCF / .molwatch.log."""


@cmd_watch.command("parse",
                   short_help="parse a trajectory file; print frame JSON")
@click.argument("input_path", metavar="input")
@click.option("--frames-only", is_flag=True,
              help="emit only the per-frame energy / max_force / time "
                   "table; skip per-atom coordinates (smaller payload)")
@click.option("--pretty", is_flag=True,
              help="indent the JSON output (default is one-payload-per-line)")
def cmd_watch_parse(input_path, frames_only, pretty):
    """Parse a SIESTA / PySCF / .molwatch.log file and emit its
    trajectory -- frames, energies, how the run ended -- as JSON to stdout.  One-shot, parses to EOF then exits.

    Same parser the watch web UI uses internally; this is the
    shell-friendly surface of it (issue #81).  Pipeable:

        molbuilder watch parse run.molwatch.log | jq '.frames[-1]'
        molbuilder watch parse - < run.out --frames-only | grep error
    """
    from .parse import ParseError
    detect_parser = _trajectory_parser_for
    from .parse.engines._helpers import trajectory_result_to_legacy_dict

    with _resolve_input_path(input_path) as resolved:
        try:
            parser = detect_parser(resolved)
            # INSIDE the try: `parse()` raises ParseError too -- a readable
            # trajectory whose stem is not a legal run label is the shipped
            # case.
            traj = parser.parse(resolved)
        except ParseError as e:          # incl. AmbiguousFormatError
            click.echo(f"Error: {e}", err=True)
            sys.exit(2)
    _say_a_file_is_not_its_run(input_path)

    payload = trajectory_result_to_legacy_dict(traj)
    # WHICH INDEX ITS ATOMS ARE LISTED BY (`model/overview.md` § 2.2b).
    atoms = _file_atoms(input_path, traj)
    if atoms is not None:
        payload[MAP_KEY] = atoms
    if frames_only:
        # Drop the heavy per-atom arrays; keep the per-frame summary
        # (iteration index, energy, max_force, and both clocks).  Useful for
        # piping a long trajectory into jq / grep without slurping
        # megabytes of coordinates.
        payload = {
            "source_format": payload["source_format"],
            "run_state":     payload["run_state"],
            "error_message": payload["error_message"],
            "iterations":    payload["iterations"],
            "energies":      payload["energies"],
            "max_forces":    payload["max_forces"],
            # Both clocks ship; either may be an all-null series when
            # the engine cannot report it (parse.md § 2a).
            "wall_clock_s":  payload["wall_clock_s"],
            "elapsed_s":     payload["elapsed_s"],
        }
    click.echo(json.dumps(payload, indent=2 if pretty else None))


@cmd_watch.command("tail",
                   short_help="poll a growing log; emit one JSON line per new frame")
@click.argument("input_path", metavar="input")
@click.option("--poll-ms", type=int, default=1000, show_default=True,
              help="poll interval in milliseconds")
def cmd_watch_tail(input_path, poll_ms):
    """Poll a still-growing trajectory; emit one JSON line per new
    frame as it lands.  The watch web UI does the same on a 15s
    timer; this is the shell-line surface of it (issue #81).

    The output is newline-delimited JSON (NDJSON): each line is a
    self-contained JSON object describing one frame.  Pipeable:

        molbuilder watch tail run.molwatch.log | jq '.energy'
        molbuilder watch tail run.out | head -5

    Loop ends when the run is over -- run_state one of 'ended',
    'stopped' or 'out_of_memory'.  'unknown' keeps polling: no
    evidence either way is not evidence of ending.
    Ctrl-C also exits cleanly.
    """
    import time
    from .parse import ParseError
    detect_parser = _trajectory_parser_for
    from .parse.engines._helpers import trajectory_result_to_legacy_dict
    from .parse.engines._run_ending import CONCLUDED

    if input_path == "-":
        click.echo("Error: stdin not supported for `watch tail` "
                   "(needs a real file to poll)", err=True)
        sys.exit(2)

    # A DIRECTORY IS A PERMANENT CONDITION, SO IT IS REFUSED BEFORE THE LOOP.
    # The loop below tolerates `ParseError` as a TRANSIENT state (the writer
    # has not flushed enough bytes to be detectable yet) and sleeps.  The
    # directory refusal is an `UnknownFormatError`, which IS a `ParseError`,
    # so raising it inside the loop would retry for ever -- a silent hang.
    _refuse_a_directory(input_path)
    _say_a_file_is_not_its_run(input_path)

    last_n = 0
    last_state = "running"
    poll_s = poll_ms / 1000.0
    try:
        while True:
            try:
                parser = detect_parser(input_path)
            except ParseError:           # incl. AmbiguousFormatError
                # Tolerate transient empty-file states at the very start
                # of a run -- the writer may not have flushed enough
                # bytes for the format to be detectable yet.
                time.sleep(poll_s)
                continue
            try:
                traj = parser.parse(input_path)
            except Exception:
                time.sleep(poll_s)
                continue

            payload = trajectory_result_to_legacy_dict(traj)
            n = len(payload["frames"])
            for i in range(last_n, n):
                line = {
                    "step":       payload["iterations"][i],
                    "energy":     payload["energies"][i],
                    "max_force":  payload["max_forces"][i],
                    "wall_clock_s": payload["wall_clock_s"][i],
                    "elapsed_s":    payload["elapsed_s"][i],
                    "n_atoms":    len(payload["frames"][i]),
                }
                click.echo(json.dumps(line))
            last_n = n
            last_state = payload["run_state"]
            if last_state in CONCLUDED:
                return
            time.sleep(poll_s)
    except KeyboardInterrupt:
        return


# --------------------------------------------------------------------- #
#  Entry points                                                         #
# --------------------------------------------------------------------- #


def _kept_as_written(text: str) -> str:
    """``text`` with each indented paragraph -- an example to type, a table
    -- marked for click to print line by line as written (its ``\\b``),
    never refilled into one run-on line that no shell takes."""
    import inspect
    kept = []
    for paragraph in inspect.cleandoc(text).split("\n\n"):
        if paragraph[:1].isspace() and paragraph.lstrip()[:1] != "\b":
            paragraph = "\b\n" + paragraph
        kept.append(paragraph)
    return "\n\n".join(kept)


def _help_as_typed(command) -> None:
    """Every command's help under ``command`` as a person reads and types
    it -- its examples and tables as written (:func:`_kept_as_written`): ONE
    place for the whole CLI."""
    for attr in ("help", "epilog"):
        said = getattr(command, attr, None)
        if said:
            setattr(command, attr, _kept_as_written(said))
    for sub in getattr(command, "commands", {}).values():
        _help_as_typed(sub)


_help_as_typed(cli)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The int-returning entry point, for ``project.scripts`` and for tests
    that call ``cli.main([...])`` directly.

    The contract (tests assert it):
      * ``--help`` / ``-h``                 -> SystemExit(0)
      * missing / unknown args / commands   -> SystemExit(2)
      * normal command completion           -> return 0 (no SystemExit)

    Click in ``standalone_mode=True`` would sys.exit() on completion
    too (breaks the int-return contract); ``standalone_mode=False``
    swallows ``--help`` exits internally and returns 0 (breaks the
    SystemExit-on-help contract).  So we run in standalone_mode=False
    and post-condition the help case by hand: if argv contained a
    help flag, re-raise as SystemExit after click handled it.
    """
    args = list(argv) if argv is not None else sys.argv[1:]
    asked_for_help = "--help" in args or "-h" in args
    # THE VERSION, FIRST, ON EVERY CALL -- on stderr, so what a command
    # prints on stdout (a JSON answer, a dry run) is untouched (the user,
    # 2026-10-18).
    from . import __version__
    click.echo(f"molbuilder {__version__}", err=True)
    # Configure the root logger so warnings emitted by L1 modules
    # (e.g. ``molbuilder.projects.list_projects`` skipping invalid
    # directory names) actually reach the user.  Without this, Python's
    # root logger has no handler attached and warnings vanish silently.
    import logging
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s: %(message)s")
    # THE READERS OF A CALCULATION'S RECORDS, registered as every surface
    # registers them at start (`calculation.register_readers`).
    from .calculation import register_readers
    register_readers()
    # THE MACHINE SNAPSHOT IS TAKEN ON FIRST USE (`diagnostics.
    # get_capabilities`), not here: it lists the conda envs, 0.76 s measured
    # (2026-09-29), and most commands never ask what the machine has.  The
    # first reader binds it for the rest of the invocation, so every
    # backend's ``is_available`` and every ``run_tool`` still read one view.
    # THE NOTES OF WHAT THE COMMAND READ -- a file of another version, a key
    # not read, a value read in today's meaning (`job-contracts.md` § 6.1b)
    # -- said after its answer, on stderr, each once.
    from .persist import notes as _read_notes
    with _read_notes() as noted:
        try:
            return _main(args, asked_for_help)
        finally:
            for words in noted:
                click.echo(f"note: {words}", err=True)


def _main(args, asked_for_help: bool) -> int:
    """:func:`main`'s command, run and its refusals said."""
    try:
        # THE PROGRAM AS TYPED in every `Usage:` line (`identity.PROG`):
        # click's own guess is "python -m molbuilder", a bare `python`.
        rc = cli.main(args=args, prog_name=PROG, standalone_mode=False)
    except click.UsageError as e:
        # Missing required command, unknown subcommand, missing arg,
        # bad type conversion -- all of these must exit(2) per the
        # contract above.
        click.echo(f"Error: {e.format_message()}", err=True)
        sys.exit(2)
    except RuntimeConfigError as e:
        # THE CONFIG REFUSING -- a malformed molbuilder.json, or a setting
        # this command needs and the file does not give -- said where it is
        # read, in the UsageError surface above (`runtime_config.
        # RuntimeConfigError`: "the CLI layer translates this into
        # click.UsageError").  A command that reads no config runs:
        # `molbuilder --help` is one; a `jobset` verb's `--help` is not, since
        # the group's header reads the file (`jobset/_cli._echo_config_root`).
        click.echo(f"Error: {e}", err=True)
        sys.exit(2)
    except click.ClickException as e:
        # Domain-level error raised by a subcommand (e.g. ASE rejecting
        # an electrode slab; an unsupported element).  Print the
        # message and exit with the exception's exit_code (default 1).
        click.echo(f"Error: {e.format_message()}", err=True)
        sys.exit(e.exit_code)
    except click.Abort:
        sys.exit(1)
    except (_BuildRefused, _BackendUnavailable) as e:
        # A BUILD REFUSED -- what was asked cannot be built, or a tool or
        # service it needs is not here -- said in the builder's own words,
        # the web page's, not a traceback (`engines/builders.md` § 1).  A
        # fault of ours is neither, and keeps its traceback.
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    rc = rc or 0
    if asked_for_help:
        sys.exit(rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
