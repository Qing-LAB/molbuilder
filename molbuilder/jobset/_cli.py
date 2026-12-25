"""``molbuilder jobset ...`` — the calculation's one grammar
(docs/execution/job-system.md § 5.3).

`molbuilder describe` writes the portable folder (floor 2); ``prep`` derives
floor 3 and everything below FOR the machine that runs it, from that
machine's record (``--target``) -- prep runs here or there (the five steps of
script-preparation.md § 3.0); ``launch`` sends ONE job -- a group, a stage
launched again, or a benchmark's trials, one job per resource shelf to the
queue, each in turn here -- and ``summarize`` reads a sweep's results back.

The verbs own no policy: ``launch`` PRINTS what it will do and the user
picks the mode and domain explicitly (assistant, not nanny; never a silent
auto-submit).

STAGE CONTRACT: ``docs/engines/stages.md`` § 6 — a bare ``§ 6.x`` below means
that document, because this module has no numbered sections of its own and
its grammar reference (``job-system.md``) has no § 6.  Stated here once rather
than repeated at each citation, the way ``task.py`` anchors the same contract.
The rule those citations lean on hardest is § 6.5: **a job always has at least
one stage**, so every verb that acts on a stage is given the stage's name.
"""

from __future__ import annotations

from ..persist import acting as _acting  # the acting verbs (`job-contracts.md` § 6.1b)

from .model import KIND_SWEEP
from ..identity import BENCH, JOBSET_PROG, TASK, WORK_KINDS, as_typed
from ..envs import hints as _hints

from pathlib import Path
from typing import List, Optional

import click

from .ledger import record as _ledger
from ..scheduler.emit import Directives
from ..scheduler.record import probe_command
from ..scheduler.kinds import names as scheduler_kinds
from ..ncdata import EXPORT_FORMATS as _EXPORT_FORMATS
from .model import JobSet
from .errors import PrepError
from .submit import SubmitError
from .runstatus import jobset_status, render_stage_status, render_status
# ONE SPELLING OF A DECLARED OPTION, an export's ask and a summary's alike.
from .commands import option_flag

#: A11: the name comes from the module that writes the file.
from .model import FILENAME as _JOBSET_FILE
# THE CATALOGUE'S NAMES the help lines and messages say
# (`runfiles.WRITTEN`).
from ..runfiles import (JOB_REQUEST_FILE, MACHINE_RECORD_FILE, ROLE_HEADER,
                        ROLE_SESSION_LOG)
# EVERY ENGINE MOLBUILDER KNOWS, the catalogue's (`runfiles.engines`) -- the
# one list `--engine` offers, never restated here.
from ..engine_table import engines as _engines


def _sweeps_in(base: Path) -> list:
    """The bench containers below ``base`` holding a sweep's set, as
    relative paths -- asked for (`materialize.sweep_set_dirs`, the search
    counterpart of `bench_container`) and read before they are named: one
    that will not load is left out rather than described as something it
    might not be."""
    from .materialize import sweep_set_dirs
    sweeps = []
    for d in sweep_set_dirs(base):
        try:
            s = JobSet.of(d)
            if s is not None and s.kind == KIND_SWEEP:
                sweeps.append(str(d.relative_to(base)))
        except (OSError, ValueError):  # unreadable: not evidence of anything
            pass
    return sweeps


def _nothing_prepared(calc) -> str:
    """R-L1, said once: a described calculation with no run prepared --
    THE EXACT COMMAND, not a placeholder (user, 2026-08-20: a detected
    problem carries the invocation that repairs it): its first group's
    prep, and a benchmark prepared beside it named, since it is not the run
    (`job-system.md` § 4)."""
    from .commands import command, words_for
    base, task = Path(calc.base), calc.task
    sweeps = _sweeps_in(base)
    first = ((calc.request.group_of(task.stages[0].name),)
             if task.stages else ())
    what = (f"no {_JOBSET_FILE} in {base}" if calc.jobset is None else
            f"{_JOBSET_FILE} in {base} holds none of the description's "
            f"stages")
    bench = (f"\nA benchmark is prepared in "
             f"{', '.join(sweeps[:3])}{'...' if len(sweeps) > 3 else ''}"
             f" -- its own verbs are `launch bench` and `summarize "
             f"bench`." if sweeps else "")
    return (f"{what}: this calculation is described "
            f"but no run is prepared yet.  `prep` derives the set from the "
            f"description:\n"
            f"    {command('prep', *words_for(TASK, groups=first), base=base)}"
            + bench)


def _load(bundle: str) -> tuple:
    """``(JobSet, folder)`` of a folder that holds no description -- a
    benchmark's bench container, which `status` reads against its
    calculation.  **When it holds no set the refusal reads the folder
    first**: a hand-built sweep in a container below, one of a
    calculation's own folders (its root named, the one door's sentence), or
    nothing here at all."""
    base = Path(bundle)
    try:
        js = JobSet.of(base)
    except ValueError as e:                      # bad schema / shape
        raise click.ClickException(str(e))
    if js is not None:
        return js, base
    sweeps = _sweeps_in(base)
    if sweeps:
        from ..task import FILENAME as _TASK_FILE
        where = ", ".join(sweeps[:3]) + ("..." if len(sweeps) > 3 else "")
        raise click.ClickException(
            f"no {_JOBSET_FILE} at the root of {base}, and no "
            f"{_TASK_FILE}: a hand-built sweep is prepared in {where}, "
            f"and its verbs are `launch bench` and `summarize bench` -- "
            f"which read a sweep through its description, so a "
            f"description-less one is launched and read by hand.")
    from .. import calcdirs
    from ..calculation import refusal
    root = calcdirs.root_of(base)
    if root is not None and Path(root).resolve() != base.resolve():
        raise click.ClickException(refusal(base))
    raise click.ClickException(
        f"no {_JOBSET_FILE} in {base} -- nothing to do.  The host "
        "describes it and `prep` derives it; run "
        f"`{as_typed('describe')}` first.")


def _flags_may_stand(calc, allocation) -> None:
    """Each launch flag stated is a value of its item, asked of the setting
    door in a prep flag's home (`engines/template.md` § 5.4) as it is typed
    -- a count of ranks, threads or GPUs above 0, a memory cap above 0 --
    refused naming the flag."""
    from ..scheduler.quantities import parse_gres_flag
    from ..template import accepts, catalogue, select
    from .model import AS_RESOURCE
    from .placement import LAUNCH_FIELDS
    engine, kind = str(calc.task.engine), str(calc.task.calculation)
    for it in select(catalogue(), engine=engine, allocation=True):
        field = AS_RESOURCE.get(it.name, it.name)
        said = getattr(allocation, field, None)
        if said in (None, ""):
            continue
        clause = accepts(it, parse_gres_flag(said) if field == "gres"
                         else said, "flag", engine=engine, kind=kind)
        if clause:
            raise click.ClickException(
                f"{LAUNCH_FIELDS[field].flag} {said}{clause}.")


def _calc_of(folder, *, as_prepared: bool = False):
    """The calculation a verb works on, opened ONCE through its door
    (`calculation.open`, A16) -- a folder that is not one, or a record that
    does not read, is the verb's refusal in the door's words.
    ``as_prepared``: `launch task` and `status`, which read what prep wrote
    -- a prepared calculation's template or job request that does not read
    is said beside its stages, never the verb's refusal."""
    from ..calculation import NotACalculation, open as _open
    try:
        return _open(folder, as_prepared=as_prepared)
    except (NotACalculation, OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from None


@click.group("jobset",
             short_help="run a calculation (stage ladder / sweep)")
def jobset_group() -> None:
    """The calculation's verbs, one grammar.
    Describing is not one of them: ``describe``, molbuilder's own command,
    writes the portable folder; ``prep`` derives everything else FOR the
    machine that runs it, from that machine's record (``prep --target``)
    -- prep runs here or there -- and ``launch`` sends a prepared group's
    job, a stage launched again, or a benchmark's trials.  Floor 3
    (``job-set.json``) is DERIVED at prep.

    ``probe`` measures a machine and ``machines`` lists the records that
    measuring produced, which is how a calculation is prepared for a
    machine other than this one."""
    _echo_config_root()


def _echo_config_root() -> None:
    """The TWO lines every jobset verb opens with -- where ``molbuilder.json``
    resolves from, and where the projects tree is, before anything else runs
    (user, 2026-08-23: *"this gives the user some root information of the
    starting point of config information"*; extended to the tree 2026-09-12:
    *"where we are looking for the project dir should always be displayed in
    molbuilder execution such that user will not need to be implicitly believe
    where it is"*).

    The tree line names its SOURCE, not just its path, because four things can
    answer (an explicit argument, ``$MOLBUILDER_PROJECTS``, ``paths.projects``,
    the default) and a bare path cannot say which did.  It prints
    unconditionally, including when the default wins: silence-when-default
    would still leave a person believing rather than knowing, which is the
    thing the instruction rules out.

    Not the full ``config:`` provenance block -- that already exists
    (`config_provenance`/`format_provenance`, on ``prep``/``launch``) and
    answers a bigger question, *what took effect*, for the commands that need
    it.  This answers a narrower one that every verb needs even when it never
    reads a `molbuilder.json` section: *which file is the starting point*.  A
    person hitting the activation refusal should not
    have to already know that the config directory is the
    file to edit -- the first line of output says so.

    A Click GROUP callback runs once, before the subcommand's own output.  It
    is skipped for the GROUP's own ``--help`` and for the bare group, and it
    RUNS for a subcommand's ``--help``: Click invokes the group's callback
    before it parses the subcommand, whose eager ``--help`` fires only then --
    so ``jobset prep --help`` prints these two lines above its usage
    (measured 2026-09-29).  Every real invocation carries them.
    """
    import click as _click
    from ..placement import machine_config_warnings
    from ..runtime_config import CONFIG_FILENAME, machine_config_path
    path = machine_config_path()
    state = "found" if path.is_file() else "not found -- defaults in effect"
    _click.echo(f"{CONFIG_FILENAME}: {path} ({state})")
    # A cwd file LOSES silently otherwise (configuration.md § 2.1a).  The line
    # above already names the resolved path; this says what that path is
    # standing in front of, which is the half a reader cannot infer.  To
    # stderr, so it reaches a person without entering piped output.
    for warning in machine_config_warnings():
        _click.echo(warning, err=True)
    from ..projects import projects_root_with_source
    _click.echo(projects_root_with_source().describe())


#: The calculation folder, spelled the same way on every verb.
def _resolve_bundle(ctx, param, value, *, must_exist: bool = True):
    """``--bundle`` names a calculation, and a calculation is always inside
    the projects tree (user, 2026-08-22).

      * not given            -> the working directory
      * anything else        -> read from the projects root, uniformly
      * either way           -> it must be INSIDE the projects root

    **Uniform, with no escape hatch.**  ``--bundle`` points at a
    CALCULATION, and a calculation outside the projects tree is not a
    calculation molbuilder manages.  One anchor, therefore, and a fence.

    **The fence is the point, not a side effect.**  `..` segments and
    absolute paths are both resolved and then checked, so no spelling
    reaches outside the tree -- the same containment the sidebar backend
    applies to every path it serves (`files.py`'s "outside every configured
    root").  Two doors onto the same tree that disagreed about what is
    reachable would be one door too many.
    """
    from ..projects import OutsideRoot, at, contain, projects_root
    root = Path(projects_root()).expanduser()
    raw = str(value)

    # THE fence is `projects.contain`, shared with the sidebar backend: the
    # working directory where nothing is named, else the tree address.
    try:
        real = contain(Path.cwd(), root) if raw == "." else at(raw, root)
    except OutsideRoot as exc:
        if raw == ".":
            raise click.BadParameter(
                f"the working directory ({exc.candidate}) is not inside the "
                f"projects tree ({exc.root}), so it names no calculation.  "
                f"Give the job's path from the projects root, e.g. "
                f"--bundle <project>/<topic>/<calculation>.")
        raise click.BadParameter(
            f"{raw!r} does not name a calculation inside the projects tree "
            f"({exc.root}): {exc.reason}.  Paths are read from the tree's "
            f"root and may not leave it, e.g. "
            f"--bundle <project>/<topic>/<calculation>.")

    if must_exist and not real.is_dir():
        raise click.BadParameter(
            f"{raw!r} is read from the projects root, and {real} is not a "
            f"directory.  Give the job's path from the projects root, e.g. "
            f"--bundle <project>/<topic>/<calculation>.")
    if not must_exist and real.exists() and not real.is_dir():
        raise click.BadParameter(
            f"{raw!r} names {real}, which exists and is not a directory.")
    return str(real)


#: ONE declaration for every verb.
#:
#: ``must_exist`` is the ONLY axis on which the verbs differ: six of them
#: -- status, prep, launch, summarize, export, scratch -- act on a
#: calculation that is already there, and `molbuilder describe` creates one.
#: That is a parameter of the one option, never a second option with its own
#: semantics -- the fence, the anchor rule and the refusal text stay single.
def _bundle_option(must_exist: bool = True):
    return click.option(
        "--bundle", "bundle", default=".",
        callback=(_resolve_bundle if must_exist
                  else _resolve_bundle_may_be_new),
        type=click.Path(file_okay=False),
        help="the calculation, as a path from the PROJECTS ROOT -- e.g. "
             "`--bundle <project>/<topic>/<calculation>` -- which works from "
             "any directory.  Omit it to use the current directory.  Either "
             "way it must be inside the projects tree"
             "."
             + ("" if must_exist else "  It need not exist yet."))


def _resolve_structure(ctx, param, value):
    """`--structure` is a tree address too (`job-contracts.md` § 2.5b).

    The same anchor and the same fence as `--bundle`; only the shape at the
    end differs, because this one names a file.  A structure belongs in
    `<project>/structure/` -- which is where the sidebar picks it from, so
    the CLI and the browser cite the same thing the same way.
    """
    if value is None:
        # transport's legitimate absence -- required-per-calculation is
        # decided in the command body, where the refusal can name why.
        return None
    from ..projects import OutsideRoot, at
    raw = str(value)
    try:
        real = at(raw)
    except OutsideRoot as exc:
        raise click.BadParameter(
            f"{raw!r} does not name a structure inside the projects tree "
            f"({exc.root}): {exc.reason}.  Paths are read from the tree's "
            f"root, e.g. --structure <project>/structure/water.xyz.")
    if not real.is_file():
        raise click.BadParameter(
            f"{raw!r} is read from the projects root, and {real} is not a "
            f"file.")
    return str(real)


def _resolve_bundle_may_be_new(ctx, param, value):
    """`--bundle` for the verb that CREATES the calculation.

    Same anchor, same fence, one difference: the folder may not be there
    yet.  `projects.contain` already declines to check existence -- that is
    why it can serve both -- so this is the existence check being skipped,
    not a second resolution rule.
    """
    return _resolve_bundle(ctx, param, value, must_exist=False)


def _slot_of(slots_opt, *, slot: str) -> str:
    """The one slot a citing kind takes, its record's ``description.cites``,
    as ``--slot NAME=PATH`` spells it -- the path as given, from the
    projects root or absolute inside it; the kind's describe resolves and
    fences it, through the door prep composes through."""
    from pathlib import Path as _P
    slots = {}
    for entry in slots_opt:
        name_, sep, cite = entry.partition("=")
        if not sep or not name_ or not cite:
            raise click.ClickException(
                f"--slot {entry!r}: spell it NAME=PATH, e.g. "
                f"--slot {slot}=<the run's folder or the pair's file it "
                f"cites, from the projects root>.")
        slots[name_] = cite
    if set(slots) != {slot}:
        raise click.ClickException(
            f"this calculation takes exactly one slot, `{slot}` -- what it "
            f"cites, named by --slot {slot}=PATH.")
    return str(_P(slots[slot]).expanduser())


def _described_by_its_kind(rec, *, out_dir, reuses, engine, run_name,
                           given, slots_opt, bias_opt, low_bias_approximation,
                           window_opt, finer) -> None:
    """A KIND DESCRIBED FROM ITS CITATION, OR FROM A CALCULATION IT EXTENDS
    -- by its own describe, its record's ``describe`` part
    (`execution/architecture.md` § 3.3), the one its own tab takes too:
    this road collects the flags, refuses the ones the kind does not take
    (``given``, by the input each names), and prints what it answers."""
    from pathlib import Path as _P

    from ..describe import DescribeError
    from ..kind_table import description_part
    from ..projects import projects_root
    door = description_part(rec.name, "describe")
    reusing = reuses is not None
    where = "beside --reuses" if reusing else f"to {rec.with_article}"
    for item, why in door.not_taken(rec.name, engine,
                                    reusing=reusing).items():
        flag, value = given[item]
        if value not in (None, ()):
            raise click.ClickException(
                f"{flag} does not apply {where} -- {why}.")
    if finer != 1 and not window_opt:
        raise click.ClickException(
            "--finer cuts the window fitted by --window finer -- name the "
            "window too.")
    window = None
    if window_opt:
        try:
            lo, hi = (float(v) for v in window_opt.split(","))
        except ValueError:
            raise click.ClickException(
                f"--window {window_opt}: two energies in eV, LO,HI.")
        window = (lo, hi, finer)
    junction = (_slot_of(slots_opt, slot=rec.description.cites)
                if slots_opt or not reusing else None)
    # THE VOLTAGES GIVEN, or none: the kind's describe says what none is
    # (a new calculation's single bias; an extension's own).
    bias = _bias_of(bias_opt) if bias_opt else None
    psml_lib = given["psml_lib"][1]
    try:
        made = door.describe(
            calculation=rec.name, engine=engine, junction=junction,
            reuses=reuses, name=None if reusing else run_name,
            dest=_P(out_dir), bias=bias,
            low_bias_approximation=low_bias_approximation,
            shared={"psml_lib": str(psml_lib)} if psml_lib else {},
            window=window, refuse_limits=False,
            tree_root=_P(projects_root()).expanduser().resolve())
    except door.NotDescribed as exc:
        raise click.ClickException(str(exc))
    except (DescribeError, OSError) as exc:
        raise click.ClickException(str(exc))
    for note in made.notes:
        click.echo(f"note: {note.message}", err=True)
    click.echo(made.headline)
    for path in made.written:
        click.echo(f"  {path.name}")
    if made.manifest is not None:
        click.echo("")
        click.echo("\n".join(made.manifest))
    # THE FIRST COMMAND A PERSON COPIES: the groups `prep task` offers.
    from .commands import prep_group_lines
    from .ready import task_state
    click.echo("")
    for line in made.after:
        click.echo(line)
    click.echo("  " + prep_group_lines(task_state(_calc_of(out_dir)).prep_offer,
                                       base=out_dir)[0])


def _bias_of(bias_opt: str) -> tuple:
    """``--bias``'s volts, as a description holds them."""
    try:
        return tuple(float(v) for v in bias_opt.split(","))
    except ValueError:
        raise click.ClickException(
            f"--bias {bias_opt!r}: a comma-separated list of volts, "
            f"e.g. --bias 0.0,0.2,0.4.")


@click.command("describe",
               short_help="describe a calculation: its description and "
                          "its job request")
@_bundle_option(must_exist=False)
@click.option("--structure", "structure", default=None, metavar="PATH",
              callback=_resolve_structure,
              help="the structure to describe, as a path from the PROJECTS "
                   "ROOT -- e.g. `--structure <project>/structure/water.xyz`. "
                   "It lives in the tree like everything else a calculation "
                   "cites.  Required for every "
                   "calculation EXCEPT transport, whose structure IS its "
                   "junction citation (--slot).")
@click.option("--stage-strategy", default=None,
              help="which shipped ladder to describe (e.g. publishable) -- "
                   "an engine's tiers.  Omit it and the calculation starts "
                   "from its kind's own stages: an optimization one stage "
                   "named 'coarse', a vibration 'freq', a transport its "
                   "five; a kind with stages of its own refuses it.")
@click.option("--name", default=None, metavar="NAME",
              help="what you call this calculation; the label and the run id "
                   "derive from it. Default: the destination folder's name.")
@click.option("--engine", default=None,
              type=click.Choice(_engines()),
              help="whose parameters these are. REQUIRED -- never assumed "
                   "-- but beside --reuses, which describes the finished "
                   "calculation's.")
@click.option("--psml-lib", default=None, metavar="DIR",
              # NO click-level exists check: the anchor rule lives in
              # pseudos.resolve_psml_lib (job-contracts § 2.5a) and
              # describe.py validates through it with the teaching refusal.
              help="where to read pseudopotentials from -- a path INSIDE "
                   "the projects tree, measured from the tree root (the "
                   "convention is `pseudopotential`).  The files travel "
                   "with the calculation; the path does not.  A SIESTA "
                   "calculation described from its structure is refused "
                   "while a species has no "
                   "pseudopotential -- here, or already in the destination "
                   "folder.  A transport calculation takes it for a cited "
                   "structure pair, whose pseudopotentials are not beside "
                   "it.")
@click.option("--vacuum", type=float, default=None, metavar="ANGSTROM",
              help="isolation vacuum (A) per side on isolated axes -- the "
                   "Cell page's vacuum edit: the box becomes the atoms' "
                   "extent plus this, a typed cell given up and said so; "
                   "refused while an axis is periodic.")
@click.option("--calculation", "calculation", required=True, metavar="TYPE",
              help="which KIND of calculation this describes -- "
                   "optimization, vibration or transport; the key into the "
                   "engine's warm-file vocabulary.  "
                   "REQUIRED -- never assumed.")
@click.option("--slot", "slots_opt", multiple=True, metavar="NAME=CITATION",
              help="a composite input (transport only): "
                   "--slot junction=<path> -- a finished relaxation run's "
                   "folder, or a structure pair's .xyz that records its "
                   "optimization.  Named "
                   "explicitly, never picked.  Beside --reuses, a frame "
                   "set whose frame 0 is the finished calculation's "
                   "junction, cited in its place (2a.16).")
@click.option("--bias", "bias_opt", default=None, metavar="V0,V1,...",
              help="transport only: the bias points in volts, starting at "
                   "0.0.  Several state "
                   "--low-bias-approximation or --no-low-bias-approximation.")
@click.option("--low-bias-approximation/--no-low-bias-approximation",
              "low_bias_approximation", default=None,
              help="transport only, with several --bias points: with the "
                   "approximation, the device and the transmission run once, "
                   "at 0 V, and each voltage's current is computed from T(E, 0) "
                   "-- T(E, V) taken as T(E, 0); without it, every voltage gets its own "
                   "device SCF and transmission.  "
                   "Required with several points, never inferred.")
@click.option("--window", "window_opt", default=None, metavar="LO,HI",
              help="with --reuses: the transmission window wanted, in eV "
                   "-- fitted to the finished calculation's grid, its "
                   "spacing and alignment, extended outward by whole "
                   "spacings until the range is covered, so every finished "
                   "energy stays a point.")
@click.option("--finer", default=1, type=int, metavar="N",
              help="with --window: the grid N times finer, an odd number, "
                   "so every finished energy stays a point.")
@click.option("--reuses", default=None, metavar="FOLDER",
              help="transport only: a finished transport calculation's "
                   "folder, from the projects root.  The new calculation "
                   "starts as its description; its first prep takes its "
                   "junction and pseudopotentials and copies in every group "
                   "the finished one already computed"
                   ".")
@_acting("describe")
def describe_cmd(structure, bundle: str,
                 stage_strategy, name, engine: str, psml_lib, vacuum,
                 calculation: str, slots_opt, bias_opt,
                 low_bias_approximation, window_opt, finer, reuses) -> None:
    """Write the portable description and its job request: the template,
    ``task.json``, ``job-request.json`` (each stage's group, nothing else
    asked yet), and the data files.  Describing is not a job verb, so it is
    not under molbuilder's `jobset`.

    **It writes no deck.**  A deck carries values that depend
    on how it will be launched, so rendering belongs to ``prep``, for the
    machine that will run it.  What this writes names no
    machine and therefore means the same thing wherever you copy it.

    The description is checked HERE, on your laptop, not on the cluster: what
    it cannot run is refused with the field named, before anything is written.
    """
    from pathlib import Path as _P

    from ..workingcopy_structure import StructureCodec
    from ..describe import DescribeError, build_description, write_description
    from ..chemistry import species_order
    from .ladder import engine_ladder, fresh_stages

    out_dir = _P(bundle)
    run_name = name or out_dir.name
    # A CALCULATION LIVES UNDER A TOPIC (`describe.refuse_place`), ONE PER
    # FOLDER AND NEVER ONE INSIDE ANOTHER (user, 2026-10-01, 2026-11-07:
    # refuse; `describe.refuse_described`) -- the two checks every door that
    # describes asks, before anything is read or written (`job-system.md`
    # § 5.1).
    from ..describe import refuse_place, refuse_described
    try:
        refuse_place(out_dir)
        refuse_described(out_dir)
    except DescribeError as exc:
        raise click.ClickException(str(exc))

    from ..kind_table import KindTableError, carrying, kind as _kind
    try:
        _rec = _kind(calculation)
    except KindTableError as exc:
        raise click.ClickException(str(exc))
    # WHAT THE KIND DOES NOT TAKE IS ITS OWN TO SAY (its `describe` part),
    # by the input each flag names: the flag, and what it was given.
    _given = {"name": ("--name", name), "psml_lib": ("--psml-lib", psml_lib),
              "structure": ("--structure", structure),
              "vacuum": ("--vacuum", vacuum),
              "stage_strategy": ("--stage-strategy", stage_strategy)}
    if reuses is not None:
        # A FINISHED CALCULATION EXTENDED belongs to a kind whose
        # description carries it (the kind table's ``description.carries``).
        if "reuses" not in _rec.description.carries:
            raise click.ClickException(
                f"--reuses belongs to --calculation "
                f"{' or '.join(carrying('reuses'))} alone"
                f".")
        _described_by_its_kind(
            _rec, out_dir=out_dir, reuses=reuses, engine=engine,
            run_name=run_name, given=_given, slots_opt=slots_opt,
            bias_opt=bias_opt, low_bias_approximation=low_bias_approximation,
            window_opt=window_opt, finer=finer)
        return
    if window_opt is not None or finer != 1:
        raise click.ClickException(
            "--window and --finer fit a transmission window to a finished "
            "calculation's grid -- they go with --reuses"
            ".")
    if engine is None:
        raise click.ClickException(
            "--engine is required -- never assumed or inferred.")
    # A KIND THAT CITES its structure (the kind table's
    # ``description.cites``) is described from the citation.
    if _rec.description.cites:
        _described_by_its_kind(
            _rec, out_dir=out_dir, reuses=None, engine=engine,
            run_name=run_name, given=_given, slots_opt=slots_opt,
            bias_opt=bias_opt, low_bias_approximation=low_bias_approximation,
            window_opt=None, finer=1)
        return
    # WHICH KINDS CITE, AND WHICH CARRY A BIAS LIST: their records'.
    from ..kind_table import kinds as _kinds
    _citing = [k for k in _kinds() if _kind(k).description.cites]
    if slots_opt or bias_opt or low_bias_approximation is not None:
        raise click.ClickException(
            f"--slot belongs to --calculation {' or '.join(_citing)}, and "
            f"--bias / --low-bias-approximation to "
            f"{' or '.join(carrying('bias'))}, alone"
            f".")
    if structure is None:
        raise click.ClickException(
            f"--structure is required -- it is what this calculation "
            f"describes (a kind that cites its structure takes none: "
            f"{', '.join(_citing)}).")

    try:
        # THE PAIR, through the one door: the geometry with its regions,
        # frozen atoms and cell -- frame 0 of a frame set, and said
        # (`model/structure.md` § 2.3, *Which frame*).
        said: list = []
        # A CALCULATION'S STRUCTURE IS IN THE USER ORDER (`model/atom-index.md`
        # § 4.2, I1): a file in an engine's order is read restored, said, and
        # one of a run whose order nothing states is refused (I9).
        whole = StructureCodec().load(structure, frames=True, said_out=said,
                                      in_user_order=True, a_copy=True)
        for notice in said:            # what the read says (structure.md § 2.3)
            click.echo(notice.message)
        if whole.n_frames > 1:
            from ..structure import frame_words
            click.echo(f"{Path(structure).name} holds {whole.n_frames} "
                       f"frames; {frame_words(0, whole.n_frames)} was taken")
        struct = StructureCodec.frame_choice(whole)
        if vacuum is not None:
            # THE ONE DOOR the Cell page edits the box through
            # (`periodicity_gate.apply_edit`, `structure-periodicity.md`
            # § 6.2): the vacuum lives on the STRUCTURE, and setting it
            # returns the box to the one derived from the atoms -- a typed
            # cell cleared, said -- and is refused while an axis is periodic.
            from ..periodicity_gate import apply_edit
            try:
                struct, box_said = apply_edit(struct, "vacuum", [vacuum] * 3)
            except ValueError as exc:
                raise click.ClickException(f"--vacuum: {exc}") from None
            for n in box_said:
                click.echo(n["message"])

        # § 6.5 (2026-08-16): a job always has at least one stage.  Without
        # ``--stage-strategy`` the ladder is ONE stage carrying no overrides
        # -- the calculation that is just the template.  One ladder form,
        # so the artifact names, the tokens and the directories are the
        # same whether a job has one rung or three.
        # THE LADDER: the pair's own, else the fresh start
        # (`ladder.fresh_stages`, the one owner) -- or, a --stage-strategy
        # named, the engine's ladder by the one rule over its presets
        # (`ladder.engine_ladder`).  A pair with a ladder of its own takes
        # no strategy: its tiers would grade nothing, the convergence
        # settings the template's own, recommended by the kind
        # (`template.md` § 6.3a) -- a vibration's one stage, `freq`
        # (`engines/vibration.md` § 2.2, `engines/vibration-siesta-run.md`
        # § 1).
        try:
            own = _rec.on(engine).ladder
        except KindTableError as exc:
            raise click.ClickException(str(exc))
        if own and stage_strategy:
            raise click.ClickException(
                f"--stage-strategy names an engine ladder's tiers; a "
                f"{_rec.noun} starts from its own -- "
                f"{', '.join(own)} -- and its convergence settings are "
                f"the template's own.")
        stages = (tuple(engine_ladder(engine, stage_strategy))
                  if stage_strategy else fresh_stages(calculation, engine))
        # The config the template is written from -- the engine's own class
        # (its record's ``config``), carrying the pseudopotential folder
        # where the engine's catalogue offers one; its identity setting is
        # the description's label, written by the describe
        # (`describe.build_description`, from `task.label_of`).
        from ..engine_table import config_class, engine as _engine
        from ..template import catalogue as _catalogue, select as _select
        _ident = _engine(engine).identity_field
        _own = {}
        if psml_lib and any(it.name == "psml_lib" for it in
                            _select(_catalogue(), engine=engine)):
            _own["psml_lib"] = psml_lib
        # WHAT THE PERSON STATED here, over the one default (`template.md`
        # § 6.3a: a vibration's relaxation settings start tight), and who
        # set each value (§ 6.6 obligation 2) -- the one
        # door every road that writes a template asks.
        from ..template import stated_config
        cfg, _said = stated_config(config_class(engine), calculation,
                                   (_own, "person"))

        # THE PSEUDOPOTENTIALS, COVERED BEFORE ANYTHING IS WRITTEN -- the
        # engine's describe findings of the folder it writes into, as the
        # hand-over asks them (`web/handover-procedure.md` § 2.2).
        from ..issues import calling
        from .engines import engine_seam
        _findings = engine_seam(engine).describe_findings
        if _findings is not None:
            with calling("describe_findings", engine=engine,
                         where="molbuilder describe"):
                _found, _refusal = _findings(struct, cfg,
                                             calculation=calculation,
                                             dest_dir=out_dir)
            if _refusal:
                # The reason first, then each error finding: what the
                # hand-over answers, its refusal with the findings beside it.
                raise click.ClickException("\n".join(
                    [_refusal] + [i.message for i in _found
                                  if i.severity == "error"]))
            for _issue in _found:
                click.echo(f"note: {_issue.message}", err=True)

        # AND THE CALCULATION'S NAME is the person's too.
        _said[_ident] = "person"
        desc = build_description(
            struct, cfg, stages,
            engine=engine, name=run_name,
            source=str(structure), calculation=calculation,
            pseudo_species=species_order(struct.elements),
            value_sources=_said,
        )
        # WHAT THE DESCRIPTION'S OWN CHECK SAYS beside a refusal it does not
        # make -- a value outside its recommended range.
        for _issue in desc.notes:
            click.echo(f"note: {_issue.message}", err=True)
        # The struct AS DESCRIBED travels: --vacuum edited it in memory,
        # and a raw copy of the source would drop that choice.  A project
        # not there yet is made whole with it (`describe.publish`).
        from ..describe import project_to_make
        made = project_to_make(out_dir)
        written = write_description(desc, out_dir, psml_lib=psml_lib,
                                    struct=struct)
        if made is not None:
            click.echo(f"Made the project {made.name} with its README and "
                       f"topic folders, as New project makes one.",
                       err=True)
    except DescribeError as e:
        raise click.ClickException(str(e))
    except (ValueError, OSError) as e:
        raise click.ClickException(str(e))

    # Always a ladder (§ 6.5), so one stage and several share one phrasing.
    ladder = (f"{len(desc.task.stages)} stage(s): "
              f"{', '.join(s.name for s in desc.task.stages)}")
    click.echo(f"Described {desc.label!r} in {out_dir} -- {ladder}.",
               err=True)
    click.echo("  " + "\n  ".join(p.name for p in written), err=True)
    # THE FIRST COMMAND A PERSON COPIES, real: the groups `prep task`
    # offers.
    from .commands import prep_group_lines
    from .ready import task_state
    click.echo(
        "\nIt names no machine. On the machine that will run it:\n  "
        + prep_group_lines(task_state(_calc_of(out_dir)).prep_offer,
                           base=out_dir)[0], err=True)


@jobset_group.command("status", short_help="every stage's state, and each "
                                           "group's next step")
@click.argument("stage", required=False, default=None)
@_bundle_option()
def status_cmd(stage, bundle: str) -> None:
    """Show each stage, its group and its state -- finished, running,
    failed, queued or pending once prepared; described, ready to launch or
    waiting before -- its warm files, and each group's next step with the
    line that moves it.  It changes nothing of yours: the one thing it
    writes is a run's ending, once, when it finds the run ended -- its
    process gone, or its queue job ended or no longer listed (into the
    run's launch record).

    With a STAGE (its name, or '#N' quoted): what it is and what happened
    to it -- its deck, what it carries, its resources, its runs, its launch
    record, what it continued from and, for a run of points, each point.
    """
    from ..calcdirs import described as _described
    base = Path(bundle)
    if _described(base):
        # THE DESCRIPTION'S LADDER (job-system.md § 5.3, 2026-10-01): every
        # stage it names, before the first prep and as prep reaches each --
        # the calculation through its one door (A16), as prepared.
        calc = _calc_of(base, as_prepared=True)
        js, sweep = calc.jobset, None
        name = _described_stage(stage, calc)
    else:
        js, base = _load(bundle)
        # A BENCH FOLDER is read against its calculation: its sweep names
        # its trials from there, and what it prints names that.  A plan with
        # no description beside it is no calculation of molbuilder's (A16).
        from .materialize import bench_owner
        owner = bench_owner(base) if js.kind == KIND_SWEEP else None
        if owner is None:
            from ..calculation import refusal
            raise click.ClickException(refusal(base))
        base = owner[0]
        calc, sweep = _calc_of(base), js
        name = (_resolve_stage_name(js, stage) if stage is not None
                else None)
    try:
        status = jobset_status(calc, sweep=sweep)
    except (OSError, ValueError, KeyError) as exc:
        # A refusal, in the verb's voice -- never a traceback.
        raise click.ClickException(str(exc))
    if name is None:
        click.echo(render_status(status))
        return
    click.echo(render_stage_status(status, name, calc=calc))


# --------------------------------------------------------------------- #
#  prep / launch -- the execution loop (job-system.md § 5.3)             #
#                                                                       #
#  One grammar: ``jobset <verb> task [--group N ...]`` and               #
#  ``jobset <verb> bench <stage> [<trial>]`` (job-system.md § 5.3).  The  #
#  KIND is a positional: the task -- the calculation, its groups named    #
#  with --group (a stage launched again alone, --stage), the answer to    #
#  the question its verbs ask -- or a benchmark of one stage             #
#  (project-layout.md § 2.3.1a).                                         #
# --------------------------------------------------------------------- #


def _stage_words(kind: str, words, stages, verb: str, *, groups=()):
    """``(stage, trial, stages)`` from what a verb was given: a benchmark's
    stage and trial by position; a task's groups by ``--group`` and its one
    stage by ``--stage``, no positional -- each refused by name where it
    does not belong (`job-system.md` § 5.3)."""
    if kind == BENCH:
        if stages or groups:
            raise click.ClickException(
                f"--{'stage' if stages else 'group'} names what a task "
                f"{verb}s; `{verb} bench` takes its stage by position: "
                f"`{verb} bench <stage>`.")
        if len(words) > (2 if verb == "launch" else 1):
            raise click.ClickException(
                f"`{verb} bench` takes a stage"
                + (" and, optionally, one trial." if verb == "launch"
                   else "."))
        return (words[0] if words else None,
                words[1] if len(words) > 1 else None, [])
    if words:
        raise click.ClickException(
            f"`{verb} task` names its groups with --group N"
            + (f", or one stage with --stage {words[0]}"
               if verb == "launch" else "")
            + ".")
    return (None, None, list(stages))


def _check_kind(kind: str, js=None) -> None:
    """The KIND positional against the bundle's actual kind.

    ``prep bench`` enumerates the grid on this machine and ``launch bench
    <stage>`` launches its trials -- or the one named -- through the same
    resolver as everything else.  What is checkable is AGREEMENT: a kind that
    contradicts the bundle's own is a typo about to act on the wrong thing.
    """
    if js is None:
        return
    actual = BENCH if js.kind == KIND_SWEEP else TASK
    if kind != actual:
        raise click.ClickException(
            f"this calculation's job set is a {js.kind}, which the grammar calls "
            f"{actual!r} -- and the command says {kind!r}.  The kind states "
            f"what the calculation IS, it does not switch modes"
            f".")


def _described_stage(stage, calc):
    """The stage a verb was given, as the description spells it, through
    the ONE resolver -- its name in any case, or ``#N``
    (`identity.resolve_stage_ref`, `job-system.md` § 5.3) -- and what the
    verb then finds, records and PRINTS (a pasted ``#2`` would be a comment
    in bash).  Asked by the verbs that name a stage the description holds
    whether or not it is prepared: the bench verbs and `status`.  ``None`` stays ``None``, and a folder with no description has
    no ladder to resolve against: its name stands."""
    from ..identity import resolve_stage_ref
    if stage is None:
        return stage
    try:
        from .naming import described_refs
        return resolve_stage_ref(described_refs(calc.base, calc.task),
                                 stage).name
    except ValueError as e:
        raise click.ClickException(str(e))


def _refuse_unprepared(calc, stage) -> None:
    """A stage the description holds and no prep has prepared is refused by
    NAME, with its prep and its launch -- what `status` says of it.
    Prepared is the one door's answer (`Calculation.job`)."""
    from .commands import block, run_first
    if stage is None:
        return
    if calc.job(stage) is None:
        raise click.ClickException(
            f"stage {stage!r} is not prepared yet -- prep it, then launch "
            f"it:\n" + block(run_first(stage, calc=calc)))


def _stage_bench_dir(calc, stage, verb: str = "launch"):
    """The stage's bench container (job-contracts.md § 6.3), resolved
    through the description — where its trials, its job-set and its verdict
    all live.  ``stage`` is the
    description's own spelling -- the verb resolved it first
    (:func:`_described_stage`); a bare invocation is refused with the ladder
    listed — § 6.5 gives every description a ladder, so there is always a
    stage to name and never a bare form to fall back to.  Returns the
    container's path."""
    from .naming import bench_dir, stage_home
    from .prep import prepared_already
    base, task = calc.base, calc.task
    # A CALCULATION THAT HAS NO BENCHMARK says so first -- `prep bench`'s own
    # answer (`bench_refusal`) -- or the command offered next is refused in
    # turn.
    from .prep_inputs import bench_refusal
    why = bench_refusal(str(task.engine), str(task.calculation))
    if why:
        raise click.ClickException(why)
    if stage is None:
        # THE STAGES WITH A BENCHMARK TO ACT ON -- a prepared one -- or, with
        # none, the prep that makes one.
        from .commands import command, name_a_stage
        from .naming import described_refs
        refs = described_refs(base, task)
        benched = [r for r in refs if prepared_already(calc, r.name)]
        if not benched:
            raise click.ClickException(
                "no stage has a prepared benchmark yet -- prep one first:\n"
                "    " + command("prep", BENCH, refs[0].name, base=base))
        raise click.ClickException(
            "which stage's benchmark? "
            + name_a_stage(verb, BENCH, benched, base=base))
    return bench_dir(base, stage_home(base, task, stage).token)


def _pick_trial(js, trial):
    """Which trial this invocation launches.  NAMED → that one (how a single
    point is re-run); refused by name against the sweep's own list.  Bare →
    ``None``: under --mode direct the whole set runs, in order, and sent to
    a scheduler it goes one job per resource shelf (`submit.plan_launch`,
    `generator.md` § 4.3a).  The trial named rides the launch's own lines
    in the ledger.
    """
    if trial is not None and not any(j.name == trial for j in js.jobs):
        raise click.ClickException(
            f"no trial named {trial!r}. This sweep's trials: "
            f"{', '.join(j.name for j in js.jobs)}.")
    return trial


def _load_bench_set(calc, stage, verb: str = "launch"):
    """``(the stage's OWN sweep record, its container)`` -- the plan's door
    asked with the container (A16)."""
    base = calc.base
    container = _stage_bench_dir(calc, stage, verb)
    try:
        js = JobSet.of(container)
    except ValueError as e:
        raise click.ClickException(str(e))
    if js is None:
        from .commands import command
        raise click.ClickException(
            f"no plan in {container.relative_to(base)}/ -- this stage has no "
            f"prepared benchmark.  Prep it first:\n    "
            + command("prep", BENCH, stage, base=base))
    return js, container


#: THE WORDS AFTER THE KIND, one text for the three verbs that take one
#: (`job-system.md` § 5.3): each prints it under its options.
KIND_WORDS_EPILOG = (
    "\b\nWORDS, after the kind:\n"
    "  task                     the calculation -- prep and launch name its\n"
    "                           groups by --group N, launch one stage by\n"
    "                           --stage NAME; summarize names none\n"
    "  bench <stage> [<trial>]  one stage measured -- the stage by its NAME\n"
    "                           (`tight`) or its number with a '#' ('#3',\n"
    "                           the NN of `03_tight`); launch only: one trial\n"
    "                           by its point's name (`G1N4C6`), omitted every\n"
    "                           trial not yet launched")

#: WHAT YOU MAY TYPE FOR THE TWO ASKS -- said ONCE, prep's; launch's
#: `--time` takes the same spelling (`TIME_METAVAR`).
#:
#: These describe the HUMAN edge only.  What the file stores and what
#: reaches the scheduler is the record's one spelling (`task.py`:
#: ``D-HH:MM:SS``), always, and neither is any of the person's business here
#: (`engines/stages.md` § 6.8a).
TIME_METAVAR = "DURATION"
TIME_HELP = ("time limit -- `4h`, `90m`, `2-00:00:00`, or a bare "
             "number of minutes.  A run on a scheduler states one -- here, "
             "its run card's `time`, or `allocation.time` in "
             f"{JOB_REQUEST_FILE} (a benchmark: here, its "
             "`bench_allocation.time`, or `allocation.time`) -- "
             "or prep refuses.  Never derived, never estimated"
             ".")
MEM_METAVAR = "SIZE"
MEM_HELP = ("how much TOTAL memory this needs -- `128G`, `80GB`, `0.5T`, or "
            "a bare number of GB.  `0` asks for all of the node's.  A run "
            "on a scheduler states one -- here, or `allocation.mem` in "
            f"{JOB_REQUEST_FILE} -- or prep refuses.")


def _duration(text):
    """`scheduler.quantities.parse_duration`, refusing in click's voice."""
    from ..scheduler.quantities import parse_duration
    try:
        return parse_duration(text)
    except ValueError as e:
        raise click.ClickException(f"--time: {e}")


def _resolve_stage_name(js, stage: str) -> str:
    """The job ``stage`` names, through the ONE resolver -- the
    question every verb that takes a STAGE asks."""
    from ..identity import resolve_stage_ref
    from .naming import stage_refs
    refs = stage_refs(js)
    try:
        return resolve_stage_ref([refs[j.name] for j in js.jobs], stage).name
    except ValueError as e:
        raise click.ClickException(str(e))


@jobset_group.command("prep", short_help="prepare the task's groups, "
                                          "or a benchmark",
                      epilog=KIND_WORDS_EPILOG)
@click.argument("kind", type=click.Choice(WORK_KINDS))
@click.argument("words", nargs=-1)
@click.option("--group", "groups", multiple=True, type=int, metavar="N",
              help="task: a group to prepare, by its number in "
                   f"{JOB_REQUEST_FILE} -- "
                   "repeated for several, each one job.  A group prepared and never launched is prepared "
                   "again.")
@_bundle_option()
@click.option("--env", default=None,
              help="force one conda env for every job (default: each job's "
                   "env by what it asks for -- the GPU env for a GPU job, "
                   "the CPU env otherwise -- which a mixed CPU/GPU ladder "
                   "needs).")
@click.option("--np", "mpi_np", type=int, default=None, metavar="N",
              help="MPI ranks for this prep -- the launch shape, which "
                   "the job request's run card states for every prep"
                   "; prep renders the deck for it.  "
                   "Stated nowhere, a SIESTA run is refused.")
@click.option("--cpus-per-task", type=int, default=None, metavar="C",
              help="cores per rank (OMP threads), the header's cores per "
                   "rank.  Stated "
                   "nowhere -- here or the run card's `omp_threads` / "
                   "`threads` -- a run is refused.")
@click.option("--gpus", "gres", default=None, metavar="N",
              help="how many GPUs -- a count; which card a node carries is "
                   "the machine's business.")
@click.option("--time", "time_", default=None, metavar=TIME_METAVAR,
              help=TIME_HELP)
@click.option("--mem", default=None, metavar=MEM_METAVAR, help=MEM_HELP)
@click.option("--max-memory-mb", type=int, default=None, metavar="MB",
              help="the run's memory cap in MB: a SIESTA run script's "
                   "ulimit -v per rank, a PySCF deck's mol.max_memory.")
@click.option("--domain", default=None, metavar="NAME",
              help="which named domain to run in (a PROBED domain from "
                   "the target's record -- a partition and a QOS together, "
                   "with its own limits).  On a scheduler a run names one "
                   "-- here, its run card's `domain`, or `allocation.domain` "
                   f"in {JOB_REQUEST_FILE} (a benchmark: here, its "
                   "`bench_allocation.domain`, or `allocation.domain`) "
                   "-- or prep refuses and lists them.")
@click.option("--target", default=None, metavar="NAME",
              help="which MACHINE this is for -- a record written by "
                   "molbuilder's `jobset probe --write --name NAME`, or "
                   "`this` for this "
                   "machine's own.  A calculation's first prep names it "
                   "whenever any other machine's record is on file -- "
                   "otherwise prep refuses, listing them; a calculation "
                   "already prepared keeps the machine of its first prep.  "
                   "Naming it is how a bench prepared on a workstation "
                   "measures the cluster instead of the desk"
                   ".")
@click.option("--sbatch/--no-sbatch", "emit_sbatch", default=True,
              help=f"write the {ROLE_HEADER} headers (default on; withheld where the target's record names a kind with no queue, `workstation`).  --no-sbatch "
                   "writes none, and then no queue, time limit or memory is "
                   "asked for.")
@click.option("--one-job", "one_job", is_flag=True,
              help="task: the groups named also as ONE job that launches "
                   "each in turn, when the one before has finished -- its "
                   "one header written too: one queue, the largest request "
                   "any group asks for, the time limits summed.  A group named "
                   "that is launched already is read as prepared.  Then "
                   "`launch task` with the same --group lines sends it"
                   ".")
@_acting("prep")
def prep_cmd(kind: str, words, groups, bundle: str, env,
             mpi_np, cpus_per_task, gres, time_, mem, max_memory_mb,
             domain, target, emit_sbatch: bool, one_job: bool) -> None:
    """Set the task's groups up to run -- each group one job -- and report
    what was done; or a benchmark of one stage.

    Renders each stage's deck and its run scripts, makes its first
    ``run-<n>`` with the stage's own files in it, and writes each group's one
    header.  What a stage takes from another stage's run is its first
    launch's to take.  **Prep printing what it resolved is what
    makes the launch a plain yes.**

    Bare ``prep task`` shows the groups and asks which, every one that
    needs a prep and is preparable offered (`ready.prep_offer`);
    ``--group`` answers without a terminal.
    """
    # THE ONE ENTRY (`job-system.md` § 5.0, plan W38 F7): the Task setup
    # tab's Prep buttons call it too.  This verb collects what the person
    # said -- the flags -- and prints the answer; the act itself is
    # `prep.prep_task`'s, and it asks nothing.
    from ..scheduler.quantities import (canonical_mem, canonical_time,
                                        parse_gres_flag)
    from .model import Resources as _Alloc
    from .prep import prep_task, template_read_first
    base = Path(bundle).resolve()
    try:
        bench_stage, _trial, _stages = _stage_words(kind, words, (), "prep",
                                                    groups=groups)
        if one_job and kind != TASK:
            raise click.ClickException(
                "--one-job sends a task's groups as one job; a benchmark's "
                "trials are sent by their shelves.")
        # A SPELLING THAT IS NO AMOUNT is refused in the verb's voice,
        # naming the flag -- through the same readers the record uses
        # (`Resources`) -- before anything is asked, so an answer is never
        # thrown away.
        for _flag, _said, _read in (("--time", time_, canonical_time),
                                    ("--mem", mem, canonical_mem),
                                    ("--gpus", gres,
                                     lambda g: g and parse_gres_flag(g))):
            try:
                _read(_said)
            except ValueError as e:
                raise click.ClickException(f"{_flag}: {e}")
    except click.ClickException as e:
        # EVERY REFUSAL IS WRITTEN DOWN (`job-system.md` § 5.0, rule 3): the
        # verb's own, before the entry -- in a described calculation only.
        from ..calcdirs import described as _described
        if _described(base):
            _ledger(base, "prep", "refused", kind=kind,
                    groups=list(groups) or None, reason=e.format_message())
        raise
    # THE CALCULATION, OPENED ONCE for the whole prep (A16) -- its template
    # read first, before the groups are asked about (`prep.template_read_first`).
    calc = _calc_of(base)
    template_read_first(calc)
    allocation = _Alloc(mpi_np=mpi_np, cpus_per_task=cpus_per_task,
                        gres=gres, time=time_, mem=mem,
                        max_memory_mb=max_memory_mb, domain=domain)
    try:
        _flags_may_stand(calc, allocation)
    except click.ClickException as e:
        _ledger(base, "prep", "refused", kind=kind,
                groups=list(groups) or None, reason=e.format_message())
        raise
    asked = None
    if kind == TASK:
        # THE TASK'S QUESTION (`job-system.md` § 5.0): the groups,
        # each prepared, launched or waiting, then which to prepare --
        # answered here, or by --group.
        groups, asked = _ask_which_groups(calc, list(groups))

    shown: list = []

    def _show(findings):
        # The preflight's notes, ONCE, before the decks are written -- the
        # entry hands them over as soon as it has them (`on_found`) -- or from
        # a refusal that carries them (`prep.PrepError`).
        if shown:
            return
        shown.append(True)
        for issue in findings:
            click.echo(f"note: {issue.message}", err=True)

    try:
        answers = prep_task(calc, kind, groups=groups, stage=bench_stage,
                            target=target, allocation=allocation,
                            env=env,
                            emit_sbatch=emit_sbatch, on_found=_show,
                            asked=asked, one_job=one_job)
    except PrepError as e:
        # WHAT IT HAD FOUND, before the refusal's sentence.
        _show(e.findings)
        for line in e.notes:
            click.echo(line)
        raise click.ClickException(str(e))
    from .prep import opened_no_run, prep_said
    said = prep_said(answers, base)
    for line in said.above:
        click.echo(line)
    for lines in said.stages:
        for line in lines:
            click.echo(line)
    if answers:
        _echo_next_step(answers[-1], base, ladder_next=opened_no_run(answers))


def _launch_unit(calc, *, told: dict, dry_run: bool = False):
    """``(what, asked)`` -- what `launch task` sends with nothing named
    (`job-system.md`, *The task*): the groups prepared and never launched
    whose upstream has finished, by the ready door (`ready.launch_offer`)
    -- one is sent (its number); several, the question which; none, the
    stages launched before, offered to launch again (a stage's name),
    beside what each waiting group waits for -- and the question put, with
    its answer, which the launch writes down after its save (``None`` when
    none was put).  With nobody to ask, refused, naming each line."""
    from .ask import choose
    from .commands import block, launch_lines
    from .ready import task_state
    base = calc.base
    try:
        state = task_state(calc)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from None
    # THE GROUPS PREP FORMED, then the stages not prepared
    # (`ready.listed_groups`): what launch sends is what prep wrote.
    gs = state.listed
    # A GROUP A SEQUENCE STILL GOING HOLDS is that job's (R-L45): not
    # offered, nor any stage of it -- the group answer's (`held`), its
    # line saying where it goes.
    in_held = {st for g in gs if g.held for st in g.members}
    ready = state.launch_offer
    if len(ready) == 1:
        return ready[0], None
    text = "the task's groups:\n" + state.listed_text()
    if ready:
        offered = [str(n) for n in ready]
        question = "which group to launch?"
        lines_for = [ln for n in ready
                     for ln in launch_lines(TASK, base=base, groups=[n])]
    else:
        again = [a.stage for g in gs for a in g.answers
                 if a.launched and a.stage not in in_held]
        if not again:
            if not any(a.prepared for g in gs for a in g.answers):
                raise click.ClickException(_nothing_prepared(calc))
            raise click.ClickException(
                text + "\nno prepared group can go yet -- each one above "
                "says why.")
        text += ("\nno prepared group can go; launched before, and "
                 "launched again:")
        offered = again
        question = "which stage to launch again?"
        lines_for = [ln for st in again
                     for ln in launch_lines(TASK, st, base=base)]
    picked = choose(text, offered[:1] if ready else [], question=question)
    # THE QUESTION AND ITS ANSWER, written down as prep's are -- by the
    # launch, after its save (`submit.LaunchPlan.held`); a dry run writes
    # nothing (§ 6.0, step 3).
    asked = (dict(about=question, offered=offered, answer=picked.words)
             if picked.asked and picked.picks and not dry_run else None)
    if not picked.asked or len(picked.picks) != 1:
        if asked is not None:
            from .ledger import record
            record(base, "launch", "question", **{**told, **asked})
        raise click.ClickException(
            text + "\nname one -- one job per launch:\n" + block(lines_for))
    one = picked.picks[0]
    if ready:
        try:
            return int(one), asked
        except ValueError:
            from .ledger import record
            if asked is not None:
                record(base, "launch", "question", **{**told, **asked})
            raise click.ClickException(
                f"{one!r}: a group is named by its number -- "
                f"{', '.join(offered)}.") from None
    return one, asked


def _ask_which_groups(calc, named) -> tuple:
    """``(groups, asked)`` -- the groups `prep task` prepares: the groups
    shown every time (`ready.groups_text`); the ones --group ``named``, or
    else the question -- every group needing a prep and preparable offered,
    Enter's answer (`ready.prep_offer`), the question and its answer
    ``asked``, which the entry writes down after its save.  With
    nobody to ask, refused, naming the line that picks them; with none to
    offer, the groups shown and none named, ``([], None)``: `prep task` with
    no group named refuses, naming the groups (`prep._prep_groups`)."""
    from .ask import choose
    from .commands import block, prep_group_lines
    from .ledger import record
    from .ready import task_state
    base = calc.base

    def _refuse(why: str) -> click.ClickException:
        # EVERY REFUSAL IS WRITTEN DOWN (`job-system.md` § 5.0, rule 3).
        record(base, "prep", "refused", kind=TASK,
               groups=list(named) or None, reason=why)
        return click.ClickException(why)

    # A DESCRIPTION OR TEMPLATE THAT DOES NOT READ is refused in its own
    # words, as prep refuses it.
    try:
        state = task_state(calc)
    except ValueError as exc:
        raise _refuse(str(exc)) from None
    gs = state.groups
    text = "the task's groups:\n" + state.text()
    if named:
        click.echo(text)
        return list(named), None
    pre = state.prep_offer
    if not pre:
        # NO GROUP TO OFFER: prep, asked with none named, refuses, naming
        # the groups (`prep._prep_groups`).
        click.echo(text)
        return [], None
    # WHAT EACH GROUP OFFERED COPIES, AND WHAT IT RUNS, for a calculation
    # that reuses a finished one -- so picking a group is agreeing to its
    # copy (`engines/transport-reuse.md` § 7, *The manifest*): the kind's own
    # reuse (its description's `reuse` part), where it has one.
    from ..kind_table import description_part
    _reuse = description_part(str(calc.task.calculation), "reuse")
    try:
        reuse = _reuse.decide(calc, pre) if _reuse is not None else None
    except PrepError as exc:
        raise _refuse(str(exc)) from None
    if reuse is not None:
        text += "\n" + "\n".join(reuse.lines(base, preview=True))
    picked = choose(text, [str(n) for n in pre],
                    question="which group(s) to prepare?")
    if not picked.asked:
        raise _refuse(
            "nobody to ask which groups to prepare (not a terminal) -- "
            "the ones offered:\n" + block(prep_group_lines(pre, base=base)))
    asked = dict(about="which group(s) to prepare", offered=pre,
                 answer=picked.words)
    try:
        answer = [int(w) for w in picked.picks]
    except ValueError:
        record(base, "prep", "question", **asked)
        raise _refuse(f"{picked.words}: groups are named by their numbers "
                      f"-- {', '.join(str(g.number) for g in gs)}.") from None
    return answer, asked


def _echo_next_step(ans, base, *, ladder_next: bool) -> None:
    """What comes next, after a prep's last answer: a benchmark's launch
    and its report, one
    command a line, prose after `#`; a sequence of groups' one job; the
    ladder's own step when the prep opened no run of its own -- every group
    copied in, already as it plans it, or launched and prepared again for its
    job request (`job-system.md`, *The next step*); else the launch with
    nothing named.  The page's card lists these itself (`task-setup.md`
    § 11)."""
    from .commands import block, command, launch_lines
    if ans.kind == BENCH:
        # The report's `execution` block is the person's to copy into
        # job-request.json (job-system.md § 7).
        click.echo("next -- launch the sweep (to the queue it goes as one "
                   "job per resource shelf):\n"
                   + block(launch_lines(BENCH, ans.stage, base=base)))
        click.echo("then -- a report to read; its `execution` block is "
                   f"yours to copy onto a run card in {JOB_REQUEST_FILE}:\n"
                   + block([command("summarize", BENCH, ans.stage,
                                    base=base)]))
        return
    seq = ans.sequence
    if seq is not None:
        click.echo("next -- send them as one job:\n"
                   + block(launch_lines(TASK, base=base,
                                        groups=seq["numbers"])))
        return
    if ladder_next:
        from .runstatus import jobset_status, render_steps
        click.echo(render_steps(jobset_status(_calc_of(base))))
        return
    click.echo("next -- launch the group that can go, each group one job:\n"
               + block(launch_lines(TASK, base=base)))


def _sum_options(command):
    """EVERY SUMMARY'S OPTIONS AS OPTIONS of ``command``
    (`summarize.sum_options`; `execution/job-system.md` § 5.3, *The summary's
    options*) -- a number
    each, its flag the option's name with dashes (`commands.option_flag`), its
    help its declaration's words.  Built when the verb is: the pairs' summaries
    are imported with it."""
    from .summarize import sum_options
    for option in reversed(sum_options()):
        command = click.option(option_flag(option.name), option.name,
                               type=float, default=None,
                               help=option.help)(command)
    return command


@jobset_group.command("summarize",
                      short_help="summarize results that exist: a sweep's "
                                 "trials, a transport's bias points, a "
                                 "vibration's displacement sweep and its "
                                 "Raman across the stages",
                      epilog=KIND_WORDS_EPILOG)
@click.argument("kind", type=click.Choice(WORK_KINDS))
@click.argument("words", nargs=-1)
@_bundle_option()
@_sum_options
def summarize_cmd(kind: str, words, bundle: str, **given) -> None:
    """Summarize results that exist -- never derive a run's own.  Three summaries, by what was
    described:

    \b
    * ``summarize bench`` reads a benchmark's trials and writes
      ``bench-result.json`` -- a recommendation, not a decision: you read it, you decide;
    * ``summarize task`` on a transport calculation reads its transmission
      points into ``<label>.transport.json``;
    * ``summarize task`` on a SIESTA vibration compares its force-constant
      stages, where it has two or more, into ``<label>.fc-sweep.json``,
      ``--tolerance-cm1`` flagging a mode whose spread exceeds it; and,
      where it has Refine Raman stages, writes its Raman across the stages at
      ``--laser-nm`` into ``<label>.raman-stages.json`` -- without it, none.

    Each option is refused where the calculation has nothing it applies
    to.  **Asynchronous by design** (user, 2026-08-12): each reads what has
    landed.  A trial reports its run's state, the run door's
    (`runs.state_of`): ``pending`` before it is launched, ``queued`` or
    ``running`` until it ends -- never a failure of the set; a transmission
    point or a stage without its result reads as pending, and one whose run
    failed says so.  Discovery is keyed by the description and
    ``job-set.json``'s own data, never by parsing directory names back.
    """
    # A TASK'S SUMMARY reads the whole calculation, and names no stage
    # (`job-system.md` § 5.3); a benchmark's, its stage.
    if kind == TASK and words:
        raise click.ClickException(
            "`summarize task` reads the whole calculation -- it names no "
            "stage.")
    stage, _trial, _ = _stage_words(kind, words, (), "summarize")
    from .summarize import summaries

    def _summing(name: Optional[str] = None) -> str:
        # WHAT ADDS UP, AND WHAT READS AN OPTION: the pairs whose record
        # names a summary (`summarize.summaries`), never a list here.
        from ..engine_table import engine as _engine
        from ..kind_table import kind as _kind
        return ", ".join(
            f"{_kind(k).with_article} on {_engine(e).words}"
            for k, e, got in summaries()
            if name is None or got.option(name) is not None)

    def _not_read(name: str) -> str:
        return (f"{option_flag(name)} is read by the summary of "
                f"{_summing(name)} alone -- drop it here")
    typed = {name: value for name, value in given.items()
             if value is not None}
    if kind != BENCH:
        # WHAT THE CALCULATION ADDS UP: the summary its kind's record names
        # on its engine (`summarize.TaskSum`, `execution/architecture.md`
        # § 3.3) -- a transport calculation's transmission points into
        # <label>.transport.json and its data file, a SIESTA vibration's
        # force-constant stages into <label>.fc-sweep.json and its Raman
        # across the stages into <label>.raman-stages.json.  Asynchronous
        # like the bench reader: a point or a stage that has not run yet
        # reads as pending, never a failure.
        from pathlib import Path as _P

        from .summarize import SumError, sum_of
        # THE CALCULATION, opened once (A16); one that does not read is
        # said in its reader's words, never read as no description.
        _calc = _calc_of(_P(bundle))
        _tt = _calc.task
        _sum = sum_of(_tt) if _tt is not None else None
        for name in typed:
            if _sum is None or _sum.option(name) is None:
                raise click.ClickException(_not_read(name))
        if _sum is None:
            from ..engine_table import engine as _engine
            from ..kind_table import kind as _kind
            _what = (f"{_kind(_tt.calculation).with_article} on "
                     f"{_engine(_tt.engine).words}" if _tt is not None
                     else "this folder")
            raise click.ClickException(
                f"`summarize task` adds up what a calculation's kind names "
                f"on its engine -- {_summing()} -- and {_what} names "
                f"nothing to add up: its stages each write their own "
                f"result, which `jobset status` and the Results tab read"
                f".  A benchmark's sweep is "
                f"`summarize bench`.")
        # A DESCRIPTION WITH NOTHING TO ADD UP, said in its summary's words;
        # then EACH OPTION WHERE THE CALCULATION HAS NOTHING IT APPLIES TO,
        # in its rule's words (`summarize.SumOption`).
        _why = _sum.why_none(_calc)
        if _why is not None:
            raise click.ClickException(_why)
        for name in typed:
            _why = _sum.option(name).why_not(_calc)
            if _why is not None:
                raise click.ClickException(f"{option_flag(name)}: {_why}")
        try:
            summed = _sum.run(_calc, _P(bundle), say=click.echo, **typed)
        except SumError as e:
            raise click.ClickException(str(e))
        click.echo(summed.text)
        for path in summed.written:
            click.echo(f"-> {path}")
        _ledger(_P(bundle), "summarize", _sum.event, **summed.ledger)
        return
    for name in typed:
        raise click.ClickException(_not_read(name))
    calc = _calc_of(bundle)
    base = calc.base
    stage = _described_stage(stage, calc)
    js, container = _load_bench_set(calc, stage, "summarize")
    _check_kind(kind, js)
    from ..runrecord import stamp
    from .summarize import run_summarize_jobset, summary_text
    # The container's job-set holds ONLY this stage's trials (U1), so the
    # SET is the scope and the verdict goes back where they live -- there
    # is no name filter anywhere (U12).
    from ..scheduler.record import UnknownTarget
    try:
        res, out_path, report = run_summarize_jobset(
            calc, js, container=container,
            now_iso=stamp(), stage=stage)
    except UnknownTarget as exc:
        raise click.ClickException(str(exc)) from None
    # THE SWEEP'S OWN NEXT STEP while a trial has not ended, winner or not
    # -- the one composer `status` says it through (`job-system.md` § 7).
    from .runstatus import jobset_status, sweep_next
    from ..parse.dirs.job import FINAL_STATES
    status = jobset_status(calc, sweep=js)
    ending = any(s.state not in FINAL_STATES for s in status.stages)
    click.echo(summary_text(res, out_path, report=report, stage=stage,
                            base=base,
                            sweep_next=sweep_next(status) if ending else None))
    _ledger(base, "summarize", "verdict-written", stage=stage,
            out=str(out_path), points=len(res.points),
            choice=res.choice,
            reported=report is not None)


def _refuse_flags_without_effect(*, kind: str, mode: str, trial, typed,
                                 each_mode=lambda: "") -> None:
    """A launch flag that would not be read is REFUSED by name, never
    ignored -- each as the one table says who reads it
    (`commands.LAUNCH_FLAGS`): its modes, the launches that take it, a
    benchmark's grouped walk alone -- with the launch as typed for each mode
    (``each_mode``, R-L4)."""
    from .commands import LAUNCH_FLAGS
    said = {flag for flag, _value in typed}
    for row in LAUNCH_FLAGS:
        if row.flag not in said:
            continue
        if kind not in row.kinds:
            raise click.ClickException(
                f"{row.flag}: {row.what} -- `launch {kind}` does not read "
                f"it.")
        if row.grouped and trial is not None:
            raise click.ClickException(
                f"{row.flag}: {row.what} -- a named trial is sent alone, and "
                f"is the selection.")
        if mode not in row.modes:
            raise click.ClickException(
                f"{row.flag}: {row.what} -- `--mode {mode}` does not read "
                f"it.\n" + each_mode())


def _changed_since_prepared(calc, plan) -> List[str]:
    """Each stage a launch sends whose records changed since its prep -- or
    cannot be compared with them now, or whose job the job request groups
    otherwise now -- a line each in `status`'s words (`ready.readiness`,
    `prepared_with.changed_words`, `prepared_with.Comparison.uncompared`,
    `ready.regrouped`): said, never refused, on every launch, a group named
    or not -- the launch runs it as it was prepared, in the job prep formed
    (`job-system.md`, *Changed since prepared*); and each stage whose runs
    one gathers, changed since its prep (`engines/transport.md` § 6.1)."""
    from .commands import reason_of
    from .ladder import inputs_of
    from .prepared_with import changed_words, changes
    from .ready import readiness
    out: List[str] = []
    seen = set()
    launched = {m.job.name for s in plan.submissions for m in s.members}
    gathers = inputs_of(calc.task)
    for s in plan.submissions:
        for m in s.members:
            stage = m.job.name
            if stage in seen:
                continue
            seen.add(stage)
            r = readiness(calc, stage)
            words = (changed_words(r.changed) if r.changed else
                     reason_of(r.uncompared) if r.uncompared else None)
            if words:
                out.append(f"  {stage}: {words.rstrip('.')} -- this launch "
                           f"runs it as it was prepared")
            if r.regrouped:
                out.append(f"  {stage}: {reason_of(r.regrouped)}")
            # THE RUNS IT GATHERS, of a stage changed since its prep (a
            # transport rung's upstream, `ladder.inputs_of`): taken as they
            # ran, the change said (`engines/transport.md` § 6.1).
            for src in dict.fromkeys(
                    u for u, _f in (gathers(calc.task, stage)
                                    if gathers is not None else ())):
                if src in launched:
                    continue
                c = changes(calc, src)
                if c.differences:
                    out.append(f"  {src}, whose run {stage} takes: "
                               f"{changed_words(c.differences)}")
    return out


def _show_and_ask(plan, *, dry_run: bool, auto_yes: bool,
                  footer=(), here: bool = False, background: bool = False):
    """**Nothing is submitted unseen** (`submission.md` S4): the exact
    ``sbatch`` line of every job about to be sent -- by the code that sends
    it -- what each follows, what only the person can judge, and what the
    request leaves to the scheduler; then the one question.  ``True`` to go.

    Every door asks it, the stage's included.  Under ``--dry-run`` the
    commands are printed by the results that
    follow, so only what the plan alone carries is said here, and nothing
    is asked: ``None``.  Otherwise the answer (`ask.Said`).  ``--yes``
    skips the question, never the output.  A run ``here`` is shown and
    asked as a submission is (user, 2026-10-05), the question offering the
    other way of running it -- in the foreground, or in the background
    (user, 2026-10-16; `job-system.md` § 6.0)."""
    from .ask import confirm
    lines = [("about to start here, in the background:" if background
              else "about to run here, waited on:") if here
             else "about to submit:"]
    for r in plan:
        if r.status == "planned":
            # NAME THE QUEUE, not only its header's lines: where several
            # queues share one partition, `-p htc` reads as *htc* to anyone
            # scanning (2026-08-30: a debug sweep was believed to have gone
            # wrong).
            lines.append(f"  {r.name}"
                         + (f"   -> domain {r.domain}" if r.domain else ""))
            lines.append(f"    {' '.join(r.command)}")
            if r.request:
                lines.append(f"    {Directives.said(r.request)}")
        elif r.status == "takes":
            lines.append(f"  {r.name}: {r.said}")
    # WHAT THE REQUEST MEANS -- a GPU's ranks, a queue's job cap -- was said
    # at prep, where a value can still change (`job-system.md` § 6.0).
    lines += list(footer)
    if dry_run:
        for line in footer:
            click.echo(line)
        return None
    if not here:
        return confirm("\n".join(lines), auto_yes=auto_yes,
                       question="submit this?")
    return confirm("\n".join(lines), auto_yes=auto_yes,
                   question=("launch in the background?" if background
                             else "launch in the foreground?"),
                   other=(("f", "foreground") if background
                          else ("b", "background")))


@jobset_group.command("launch", short_help="launch what is prepared",
                      epilog=KIND_WORDS_EPILOG)
@click.argument("kind", type=click.Choice(WORK_KINDS))
@click.argument("words", nargs=-1)
@click.option("--group", "groups", multiple=True, type=int, metavar="N",
              help="task: the group to launch, by the number it was "
                   "prepared in -- the one `status` shows, never the job "
                   "request's again -- its stages as one job.  A "
                   "group goes whole the first time.  Repeated: the groups "
                   "as ONE job that launches each in turn, when the one "
                   "before has finished -- its header the one `prep task "
                   "--group ... --one-job` wrote.")
@click.option("--stage", "stages", multiple=True, metavar="NAME",
              help="task: ONE stage, by name or '#N' -- a member launched "
                   "again alone, or a group holding only it.")
@_bundle_option()
@click.option("--mode", type=click.Choice(["submit", "direct", "ask"]),
              default=None,
              help="HOW to launch, which is a fact about this MACHINE and not "
                   "about the layout: 'direct' = run it here with bash; "
                   "'submit' = hand it to this machine's scheduler; "
                   "**'ask' = submit NOTHING and report when it "
                   "would start** (the scheduler asked about the line "
                   "submit would send, its kind's ask -- "
                   "scheduler/kinds.toml), so you can change the request at "
                   "prep and "
                   "ask again before committing.  'ask' needs a login "
                   "node -- there is no prediction without the cluster.  "
                   "**Defaults to `launch.mode` in molbuilder.json**"
                   "; pass it only to override that.")
@click.option("--dry-run", is_flag=True,
              help="print the exact command each job WOULD get; launch "
                   "nothing, write nothing.")
@click.option("--time", "time_text", default=None, metavar=TIME_METAVAR,
              help="submit and ask: a submitted job's time limit, restated on the "
                   "line that sends it -- for a run launched again that ran "
                   "out of it.  Every other value -- the queue, ranks, cores, "
                   "GPUs, memory -- is the header prep wrote, sent as it is"
                   ".")
@click.option("--yes", "-y", "auto_yes", is_flag=True,
              help="take what is shown without being asked.  The request is "
                   "still printed -- --yes skips the question, never the "
                   "output.")
@click.option("--cold", is_flag=True,
              help="ONE stage: at its first launch, it takes nothing from "
                   "the stage it continues from -- it starts from the "
                   "calculation's structure; launched again, nothing from a "
                   "run of its own.  Without it, a first launch takes the "
                   "newest run of the stage it continues from -- the stage "
                   "before it; a SIESTA displacement sweep's later stage, "
                   "the first, whose relaxation it takes over -- which must "
                   "have finished, and a launch again continues from its own "
                   "latest run, however it ended.")
@click.option("--from", "from_attempt", default=None,
              metavar="NN_STAGE/run-N",
              help="ONE stage: the run it continues from, by its folder -- "
                   "e.g. '01_coarse/run-0' -- at its first launch, or "
                   "launched again, taken as said: its restart files copied "
                   "in; for a SIESTA displacement sweep's later stage, the "
                   "run whose relaxation it takes over.  A transport stage, "
                   "and a SIESTA vibration's first stage, have no run to "
                   "name.")
@click.option("--gather", is_flag=True,
              help="ONE transport stage launched again: take its inputs anew "
                   "-- the newest run of each stage upstream, under the "
                   "gather's gates -- instead of those its last run was "
                   "given.")
@click.option("--trial-timeout", "trial_timeout_min", default=None,
              type=click.IntRange(min=1), metavar="MINUTES",
              help="a benchmark's walk (`launch bench <stage>`, here or "
                   "sent to its queue): kill any single trial after this many "
                   "minutes so the rest of the walk still runs; the killed "
                   "trial reads failed.  Unstated, no per-trial bound "
                   "exists -- each trial runs until it ends, or the job's "
                   "time limit.")
@click.option("--foreground", is_flag=True,
              help="--mode direct: run it here and wait for it, the launch "
                   "ending with how the run ended.  Without it a run here "
                   "starts in the background and the launch returns at once, "
                   "leaving it running -- closing the terminal does not end "
                   "it, molbuilder's `jobs stop` does -- and nothing is lost: "
                   "the run script copies everything it prints into its "
                   f"{ROLE_SESSION_LOG} in the run folder, a walk appends "
                   "each member's output to its log under launch/, and `jobset "
                   "status` follows the run.  Either way the question "
                   "offers the other one.")
@click.option("--in-sequence", "in_sequence", default=None, metavar="NAME",
              help="typed by a sequence of groups' walk alone: this group's "
                   "launch runs inside the sequence NAME's job, each run "
                   "recording that job.")
@click.option("--in-job", "in_job", default=None, metavar="ID",
              help="typed by a sequence of groups' walk alone, with "
                   "--in-sequence: the job's address -- a queue job's id, "
                   "or a walk run here's <host>-<pid>.")
@click.option("--only", "only_side", default=None,
              type=click.Choice(["cpu", "gpu"]),
              help="a grouped bench: send just this side of a sweep that "
                   "spans CPU and GPU trials.  The "
                   "other side stays pending; a later `launch bench` sends "
                   "it.")
@_acting("launch")
def submit_cmd(kind: str, words, groups, stages, bundle: str, mode: str,
               dry_run: bool, time_text, auto_yes, cold, from_attempt,
               gather, foreground, trial_timeout_min, in_sequence, in_job,
               only_side) -> None:
    """Launch a prepared group, a stage again, or a benchmark's trials: run
    it here (direct) -- in the background, unless ``--foreground`` or your
    answer waits for it -- hand it to the machine's scheduler (submit), or
    ask the scheduler
    when it would start (ask).  Run ``prep`` first.  Before anything is sent
    the exact line is shown and you are asked; ``--dry-run`` shows it and
    sends nothing.

    ``--mode`` falls back to ``launch.mode``.
    """
    # EVERY REFUSAL IS WRITTEN DOWN (`job-system.md` § 6.0, step 5): the
    # entry writes its own, and the verb the ones it says before it calls
    # the entry -- in a described calculation only, a folder that is not one
    # getting no ledger of ours; a dry run writes nothing.  WHAT THE VERB
    # WAS TOLD, one record filled in as the verb learns it -- the kind, what
    # was named (a benchmark's stage and one trial by position; a task's
    # group by --group, or one stage by --stage, § 5.3), the mode and where
    # it came from, the flags as typed, which config files answered -- on
    # every line, the verb's refusals and the entry's alike.
    groups = sorted(set(groups))
    group = groups[0] if len(groups) == 1 else None
    told = {"kind": kind, "stage": list(stages) or None,
            "group": (group if len(groups) < 2 else list(groups)),
            "trial": None, "mode": mode,
            "flags": _typed(click.get_current_context()),
            # A GROUP'S LAUNCH INSIDE A SEQUENCE'S JOB, on every line.
            **({"in_sequence": in_sequence, "in_job": in_job}
               if in_sequence is not None else {})}
    try:
        stage, trial, stages = _stage_words(
            kind, words, stages, "launch", groups=groups)
        if (in_sequence is None) != (in_job is None) or (
                in_sequence is not None
                and (kind != TASK or group is None or mode != "direct"
                     or not foreground or not auto_yes or stages)):
            raise click.ClickException(
                "--in-sequence and --in-job are typed by a sequence of "
                "groups' walk alone: both, with one --group, --mode direct "
                "--foreground --yes.")
        if kind == TASK and len(stages) > 1:
            raise click.ClickException(
                "--stage names ONE stage -- a member launched again alone; "
                "stages launched together are a group, by its number: "
                "--group N.")
        if kind == TASK and stages and groups:
            raise click.ClickException(
                "--group and --stage are two answers to one question: the "
                "group to launch, or one stage.")
        if kind == TASK and stages:
            stage = stages[0]
        told.update(stage=stage, trial=trial)
        # A GROUP'S LAUNCH INSIDE A SEQUENCE'S JOB reads, from its plan to
        # the last line it prints, as a reader inside that job
        # (`joblist.inside`, `job-system.md` § 6.0).
        from ..joblist import inside
        with inside(in_job if in_sequence is not None else None,
                    in_sequence):
            _launch(told, kind, stage, trial, bundle, mode, dry_run,
                    time_text, auto_yes, trial_timeout_min, only_side, cold,
                    group, from_attempt=from_attempt, gather=gather,
                    foreground=foreground,
                    several=tuple(groups) if len(groups) > 1 else (),
                    in_sequence=in_sequence, in_job=in_job)
    except SubmitError as e:
        # the entry's refusal, which the entry wrote down
        raise click.ClickException(str(e)) from None
    except click.ClickException as e:
        from ..calcdirs import described as _described
        if not dry_run and _described(bundle):
            _ledger(bundle, "launch", "refused", reason=e.format_message(),
                    **told)
        raise


def _typed(ctx) -> list:
    """THE LAUNCH FLAGS AS TYPED, ``[flag, value]`` in the help's order --
    each row of the one table (`commands.LAUNCH_FLAGS`) the line gave a
    value: recorded with what the verb was told, refused where it would not
    be read, and carried by every line that offers this launch again in
    another mode (`commands.launch_with`)."""
    from .commands import LAUNCH_FLAGS
    rows = {r.flag for r in LAUNCH_FLAGS}
    out = []
    for param in ctx.command.params:
        flag = next((o for o in param.opts if o in rows), None)
        value = ctx.params.get(param.name)
        if flag is not None and value not in (None, False):
            out.append([flag, value])
    return out


def _how_runs_ended(results, plan, calc, sweep):
    """A RUN HERE, WAITED ON, IS SAID AS IT ENDED (`job-system.md`, *A run
    here, waited on*): every member of a submission that ran here is read
    through the one status door -- the rows `jobset status` prints, a swept
    rung's from its points, a benchmark's trials against its calculation, as
    `status` reads them -- and a submission any member of which did not
    finish is ``failed``, the row's own words its ``detail``.  It runs
    after the send, so nothing here is a refusal: a status that does not
    read is said on each submission's line, and the launch ends with 1.
    A group's launch inside a sequence's job reads as a reader inside that
    job (`joblist.inside`, set around the whole launch by the verb): its
    runs by their own files, its walk having returned (`job-system.md`
    § 6.0, *A sequence of groups*).  Each run's address is removed once
    this is said -- read while it is on the jobs list, a process gone with
    no marker written is recorded as its run's end (`runs.concluded`); a
    read that fails keeps it, for `molbuilder jobs status` to say."""
    if not any(r.status == "ran" for r in results):
        return results
    from dataclasses import replace
    from ..identity import jobs_as_typed, stage_key
    from ..joblist import forget
    from .runstatus import jobset_status
    try:
        # THE ROWS ARE THE DESCRIPTION'S LADDER (A16: the calculation as
        # the verb opened it); a sweep's are its own trials.
        rows = {stage_key(s.ref.name): s for s in jobset_status(
            calc, sweep=sweep).stages}
    except (OSError, ValueError, KeyError) as exc:
        return [replace(r, status="unread", detail="; ".join(
                    [f"the run ended, and how it ended could not be read: "
                     f"{exc} -- `{jobs_as_typed('status')}` says it"]
                    + ([r.detail] if r.detail else [])))
                if r.status == "ran" else r for r in results]
    for r in results:
        if r.address is not None:
            forget(r.address)
    # A SEQUENCE OF GROUPS has no member of its own: every stage of its
    # groups is read, a group it never reached said as its row stands.
    members = {s.name: ([st for g in s.sequence["groups"]
                         for st in g["stages"]] if s.sequence
                        else [m.job.name for m in s.members])
               for s in plan.submissions}
    out = []
    for r in results:
        if r.status != "ran":
            out.append(r)
            continue
        said = []
        for name in members.get(r.name, []):
            row = rows.get(stage_key(name))
            if row is None:
                said.append(f"{name}: not in the status")
            elif row.state != "finished":
                said.append(f"{name}: {row.state}"
                            + (f" -- {row.detail}" if row.detail else ""))
        # THE LAUNCH'S OWN WORDS STAY: an address not kept, a record not
        # written, said after how its runs ended.
        out.append(replace(r, status="failed", detail="; ".join(
                       said + ([r.detail] if r.detail else [])))
                   if said else r)
    return out


def _launch(told: dict, kind: str, stage, trial, bundle: str, mode: str,
            dry_run: bool, time_text, auto_yes, trial_timeout_min, only_side,
            cold: bool, group=None, *, from_attempt=None,
            gather: bool = False, foreground: bool = False,
            several: tuple = (), in_sequence: Optional[str] = None,
            in_job: Optional[str] = None) -> None:
    """The launch verb's body (:func:`submit_cmd`, which writes down any
    refusal it raises).  ``told`` is what the verb was told, filled in as
    the body learns it: the mode and where it came from, the stage as the
    description spells it, which config files answered -- every line of
    the ledger carries it."""
    mode_source = "--mode flag"
    typed = told["flags"]

    # ------------------------------------------------------------------ #
    #  Which work -- before which queue, which is read off this work      #
    # ------------------------------------------------------------------ #
    # A QUESTION PUT BEFORE THE PLAN -- which group -- is the launch's to
    # write, after its save (`submit.LaunchPlan.held`).
    held_q = None
    # THE CALCULATION, OPENED ONCE for the whole launch (A16): the plan
    # sent, every gate, the send and what it says after read this one --
    # as prepared: what prep wrote is what it sends.
    calc = _calc_of(bundle, as_prepared=kind != BENCH)
    bench = None
    if kind == BENCH:
        # the stage's own sweep record, from its bench container (§ 6.3) --
        # with the folder it lies in, which the send reads it again from
        stage = told["stage"] = _described_stage(stage, calc)
        bench = _load_bench_set(calc, stage, "launch")
        js = bench[0]
    else:
        js = calc.jobset
        if js is None:
            raise click.ClickException(_nothing_prepared(calc))
    base = calc.base
    _check_kind(kind, js)
    # This machine's `launch.mode` when no --mode is given (configuration
    # § 4), and every flag the mode refuses -- before any question, so
    # an answer is never thrown away; the refusal says the launch as typed
    # with each mode.
    words = tuple(w for w in (stage, trial) if w is not None)
    groups = list(several) or ([group] if group is not None else [])

    def each_mode() -> str:
        # THE LAUNCH AS TYPED, with each mode this machine takes -- a run
        # here's line without a queue's flags, a queue's without a run
        # here's (`commands.launch_with`).
        from .commands import block, launch_with, takes_a_queue
        return block([launch_with(kind, *words, base=base, mode=m,
                                  typed=typed, groups=groups)
                      for m in (("direct", "submit") if takes_a_queue(base)
                                else ("direct",))])
    if mode is None:
        from ..runtime_config import get_launch_mode
        try:
            mode = get_launch_mode()
        except Exception as exc:
            # A malformed config is ITS OWN error.
            raise click.ClickException(
                f"the launch block could not be resolved from config: "
                f"{exc}\n  Fix the config.") from exc
        if not mode:
            # Unset is a refusal, never a derivation: deciding `submit` from
            # a DETECTED scheduler would gate submission on detection, which
            # configuration.md § 4 forbids.  THE WAY ON AS COMMANDS, one
            # per mode the machine takes.
            raise click.ClickException(
                "no --mode, and molbuilder.json sets no `launch.mode`.\n"
                "  'direct' runs it here with bash; 'submit' hands it to the "
                "scheduler.  Set launch.mode once for this machine"
                ", or say the mode on the line:\n"
                + each_mode())
        mode_source = "launch.mode (config)"
    told.update(mode=mode, mode_source=mode_source)
    _refuse_flags_without_effect(kind=kind, mode=mode, trial=trial,
                                 typed=typed, each_mode=each_mode)
    time_s = _duration(time_text)
    if kind == BENCH:
        only = _pick_trial(js, trial)            # None: every trial
    else:
        # The description's spelling from here on -- what the ledger
        # records and every line prints -- and a stage it holds that is not
        # prepared, said so.
        if several:
            # SEVERAL GROUPS, one job launching each in turn: the entry
            # plans it (`submit._plan_sequence`).
            pass
        elif group is None and stage is None:
            # NOTHING NAMED: the prepared groups whose upstream has
            # finished, one sent and several asked; none, the stages
            # launched before (`job-system.md`, *The task*, D3).
            picked, held_q = _launch_unit(calc, told=told, dry_run=dry_run)
            if isinstance(picked, int):
                group = told["group"] = picked
            else:
                stage = picked
        if group is None and not several:
            stage = told["stage"] = _described_stage(stage, calc)
            _refuse_unprepared(calc, stage)
            only = stage = told["stage"] = _resolve_stage_name(js, stage)
        else:
            only = None
    # THE WORDS EVERY PRINTED LAUNCH REPEATS: the stage and its trial; a
    # group by its number (``groups``).
    words = tuple(w for w in (stage, trial) if w is not None)
    groups = list(several) or ([group] if group is not None else [])
    grouped = kind == BENCH and trial is None

    # THE QUEUE is the one the work's prep recorded (`submit.plan_launch`;
    # floor 7 never works out a launch, `architecture.md` § 2.1).
    # The same provenance line prep printed, at the LAST moment before the
    # launch -- the mode above may have come from config, and this names
    # which file said so (user request 2026-08-12).
    from ..runtime_config import config_provenance, format_provenance
    prov = config_provenance(project_dir=base)
    click.echo(format_provenance(prov))
    from .submit import ask_launch, plan_launch, send_launch

    # A grouped bench's per-trial bound.  NOTHING IS DERIVED (user
    # dictation, 2026-08-24): --trial-timeout is itself or absent.
    _bound_s = (trial_timeout_min * 60 if trial_timeout_min is not None
                else None)

    # 1 · THE PLAN, made once (`job-system.md` § 6.0): what is shown, what
    # the question is about and what the send carries out are one object.  The
    # entry writes its own decisions down, with what this verb was told on
    # each line; a dry run writes nothing.
    told.update(provenance=prov,
                # A LAUNCH'S WALL, as typed: the value it restates is
                # recorded in the launch record too (§ 6.0).
                **({"time": time_text} if time_text else {}),
                **({"trial_timeout_s": _bound_s, "side": only_side}
                   if grouped else {}))
    # WHAT WAS ASKED BEFORE THE PLAN goes with it: written before its
    # refusal, or after the send's save (`plan_launch`'s ``held``).
    inside = None
    if in_sequence is not None:
        # A GROUP'S LAUNCH INSIDE A SEQUENCE'S JOB (`job-system.md` § 6.0):
        # its record read from the calculation's `launch/` (R-L46).
        from .submit import Inside, SubmitError as _SE
        try:
            inside = Inside.of(base, in_sequence, in_job)
        except _SE as exc:
            raise click.ClickException(str(exc)) from None
    plan = plan_launch(calc, bench=bench, mode=mode, only=only,
                       side=only_side,
                       time_s=time_s, trial_timeout_s=_bound_s,
                       told=told, record=not dry_run, cold=cold,
                       group=group, from_attempt=from_attempt,
                       gather=gather, background=not foreground,
                       held=[held_q] if held_q is not None else [],
                       groups=several, inside=inside)
    from .commands import command
    if mode == "ask":
        # NOTHING IS SAVED OR SENT: what was asked is written now.
        for facts in plan.held:
            plan.record("question", **facts)
        results = ask_launch(plan)
        # NOTHING WAS SUBMITTED.  The line the scheduler was asked about is
        # the line that WOULD be sent, the header its prep wrote, plus its
        # kind's ask -- so what is printed here and what launch would do
        # cannot drift.
        from .ask import prediction_table
        import dataclasses as _dcs
        preds = [_dcs.replace(r.prediction, label=r.name)
                 for r in results if r.prediction is not None]
        ran = [r.name for r in results if r.status == "already run"]
        skipped = [r.name for r in results if r.status == "not asked"]
        click.echo("")
        if preds:
            click.echo(prediction_table(preds))
        if ran:
            # Said plainly, not as a refusal: asking about a finished trial
            # creates nothing, so there is nothing to warn about.
            click.echo("  already run, so not asked: " + ", ".join(ran))
        if skipped:
            from .submit import ASK_MAX_QUERIES
            click.echo(f"  NOT asked (past {ASK_MAX_QUERIES} queries): "
                       + ", ".join(skipped))
        for r in results:
            if r.status == "takes":
                # a stage launched before: asking created nothing (the
                # attempt opens at launch), and the line asked about is
                # the one that attempt would send.
                click.echo(f"  {r.name}: {r.said}")
        if not preds:
            click.echo("\n  nothing left to ask about here.")
            if ran:
                click.echo("  read what they measured:\n    "
                           + command("summarize", BENCH, stage, base=base))
            return
        click.echo("")
        # "nothing to wait for" followed by an sbatch preview reads as a
        # contradiction (user, 2026-08-28): on a scheduler-less machine
        # nothing WOULD be sent, so nothing is previewed.
        # THE LAUNCH AS A COMMAND, its flags as typed (`commands.
        # launch_with`).
        from .commands import block, launch_with
        if not all(p.no_scheduler for p in preds):
            # EVERY LINE ASKED ABOUT, and every value of the header it sends
            # (`submission.md` S4) -- what the answer is an answer about.
            for r in results:
                if r.prediction is None:
                    continue
                click.echo(f"  would send {r.name}"
                           + (f"   -> domain {r.domain}" if r.domain else "")
                           + f"\n    {' '.join(r.command)}")
                if r.request:
                    click.echo(f"    {Directives.said(r.request)}")
            click.echo("  to send it, when the answer suits you:\n"
                       + block([launch_with(kind, *words, base=base,
                                            mode="submit", typed=typed,
                                            groups=groups)]))
        else:
            click.echo("  run it here instead:\n"
                       + block([launch_with(kind, *words, base=base,
                                            mode="direct", typed=typed,
                                            groups=groups)]))
        return

    # 2 · SHOWN, and 3 · ASKED -- once, for the whole plan.  A dry run stops
    # here and writes nothing, the ledger included (§ 6.0, step 3).
    shown = plan.shown()
    # WHERE A WALK'S OUTPUT GOES: each member's into the walk's log -- a
    # benchmark's trials, a group's stages, a sweep's points -- so the
    # terminal shows nothing while it runs (the unit 11 review)
    from .ledger import rel_to
    walks = ["  the walk's output: " + rel_to(base, s.log)
             for s in plan.submissions if s.direct and s.log]
    # WHERE A RUN HERE IS READ, in the background or not -- the question
    # may choose either: its own folder, the run script's session log
    # holding everything it prints, the engine's stdout its own output
    # (`runfiles.stdout_roles`).
    from ..runfiles import stdout_roles
    walks += ["  its output: " + rel_to(base, m.run_dir) + "/ -- the "
              f"{ROLE_SESSION_LOG} holds everything the run script prints, "
              f"the {stdout_roles(js.engine)[0]} the engine's own"
              for s in plan.submissions if s.direct and not s.log
              for m in s.members]
    footer = walks + (["  per-trial bound: "
               + (f"{_bound_s // 60} min" if _bound_s else
                  "none -- each trial runs until it ends"
                  + ("" if mode == "direct" else ", or the job's time limit"))]
              if grouped else [])
    # A MEMBER CHANGED SINCE ITS PREP, SAID BEFORE IT RUNS (`job-system.md`,
    # *Changed since prepared*): the launch sends what prep wrote, and the
    # person reads first, in the words `status` says it, that this is not
    # the description as it stands now.
    if kind == TASK:
        footer = _changed_since_prepared(calc, plan) + footer
    if dry_run:
        _show_and_ask(shown, dry_run=True, auto_yes=auto_yes, footer=footer)
        results = shown
    else:
        # EVERY LAUNCH IS SHOWN AND ASKED, a run here as a submission is
        # (user, 2026-10-05) -- `--yes` the answer given in advance.  With
        # nobody to ask the entry refuses it, written down, so a script is
        # never told it went (`submission.md` S4).
        answer = _show_and_ask(shown, dry_run=False, auto_yes=auto_yes,
                               footer=footer, here=(mode == "direct"),
                               background=plan.background)
        # 4 · THE SEND, and 5 · THE RECORD -- the answer written down, a *no*
        # too (W55 D6), and each submission the moment it goes: a run here
        # when it starts, a scheduler job when it has its id.
        try:
            results = send_launch(plan, said=answer)
        finally:
            if plan.saved:
                # THE STATE A REDO OF THE GROUP RESTORES, named where the
                # person reads it -- a send the scheduler then refuses too --
                # as prep names its own (`checkpointing.md` § 9).
                click.echo(plan.saved)
        if not answer:
            click.echo("nothing submitted." if mode == "submit"
                       else "nothing launched.")
            return
        if not plan.background:
            results = _how_runs_ended(results, plan, calc,
                                      js if kind == BENCH else None)

    verb = (("WOULD start in the background" if plan.background
             else "WOULD run") if dry_run
            else "result")
    for r in results:
        tail = (f"job {r.job_id}" + (f" -- {r.detail}" if r.detail else "")
                if r.job_id else
                (f"rc={r.returncode}"
                 + (f" -- {r.detail}" if r.detail else "")
                 if r.returncode is not None else
                 (r.detail or "") if r.status in ("started", "submitted")
                 else ""))
        # a skipped trial was not run and WOULD not be -- its verb says so;
        # a trial or a point riding a shelf or a chain is launched BY that
        # one command
        v = ("skip     " if r.status == "skipped"
             else "rides    " if r.status == "rides"
             # WHAT A MEMBER TAKES, said beside the line that sends it --
             # no command of its own
             else "takes    " if r.status == "takes"
             else "pending  " if r.status == "stays pending"
             # A RUN HERE THAT DID NOT FINISH says so in its first word.
             else "FAILED   " if r.status == "failed"
             else "UNREAD   " if r.status == "unread"
             else verb)
        click.echo(f"  {v}  {r.name:<12} {' '.join(r.command)}  "
                   f"[{r.shown}] {tail}".rstrip())
        if r.request:
            click.echo(f"  {'':9}  {Directives.said(r.request)}")
    # A PARTIAL SUBMISSION SAYS SO, LOUDLY.  One shelf refused by the
    # scheduler does not cancel the others, so the run can end with some
    # jobs queued and some not; the refused shelves' trials stay pending,
    # so re-running `launch` picks up exactly them.
    _refused = [r for r in results if r.status == "scheduler refused"]
    if _refused:
        click.echo("")
        click.echo(f"  {len(_refused)} group(s) the scheduler refused -- "
                   f"their trials stay pending, the rest are queued:")
        for r in _refused:
            click.echo(f"    {r.name}")
            for _l in (r.detail or "").splitlines():
                click.echo(f"      {_l}")
        click.echo("  Re-run this launch after fixing the ask; the groups "
                   "already queued are skipped.")
    if not dry_run and kind == BENCH:
        # ONE COMMAND A LINE, the sentence above it (`commands`).
        click.echo("next -- read the measurements once they have run:\n    "
                   + command("summarize", BENCH, stage, base=base))
    elif not dry_run:
        # THE NEXT STEP, read after what was sent (`job-system.md`, *The
        # task*, *The next step*): every group, and the line that moves it
        # -- after the send, said, never a refusal.
        from .runstatus import jobset_status, render_steps
        try:
            click.echo(render_steps(jobset_status(calc)))
        except (OSError, ValueError, KeyError) as exc:
            click.echo(f"the next step could not be read: {exc}\n    "
                       + command("status", base=base))
    # A RUN HERE THAT DID NOT FINISH ENDS THE LAUNCH WITH 1 (`job-system.md`,
    # *A run here, waited on*): how it ended is on its line above, in the
    # status door's words, so a script trusting the exit status is told.
    if not dry_run and any(r.status in ("failed", "unread")
                           for r in results):
        click.get_current_context().exit(1)


# --------------------------------------------------------------------- #
#  probe -- this machine's record, read off the machine.                #
# --------------------------------------------------------------------- #

#: Marks a key a row does not carry, so the field diff below can tell
#: *absent* from ``null`` -- the very distinction the record keeps.
_ABSENT = object()


def _domains_shown(before, probed):
    """What the domains consent question SHOWS -- judgeable, never two
    identical name lists (2026-08-28: the real change was field-level,
    the prompt printed only names, and the user was asked to judge the
    invisible).

    Name lists when the domain SET changed; otherwise the changed FIELDS
    per domain, with identical changes grouped ("all 9 domains: ...").
    ``null``/``absent`` are printed as the record means them.
    """
    b_names = [d.name for d in before]
    p_names = [d.name for d in probed]
    if b_names != p_names:
        return b_names, p_names

    def _say(v):
        return ("null" if v is None else
                "absent" if v is _ABSENT else repr(v))

    by_change = {}                        # change text -> [domain names]
    for b, p in zip(before, probed):
        br, pr = b.to_row(), p.to_row()
        moved = sorted(k for k in set(br) | set(pr)
                       if br.get(k, _ABSENT) != pr.get(k, _ABSENT))
        if moved:
            desc = ", ".join(f"{k} {_say(br.get(k, _ABSENT))} -> "
                             f"{_say(pr.get(k, _ABSENT))}" for k in moved)
            by_change.setdefault(desc, []).append(b.name)
    bits = []
    for desc, names in by_change.items():
        who = (f"all {len(names)} domains" if len(names) == len(before)
               else ", ".join(names))
        bits.append(f"{who}: {desc}")
    return "(same domains)", "; ".join(bits) or "(same domains)"


def _probe_consent_merge(before, probed, *, yes: bool):
    """`configuration.md` M-6: a probe over an EXISTING record asks per
    difference which value survives -- consent, never a clobber.

    ``--yes`` takes every probed value (scripts).  Otherwise each
    difference is a question defaulting to No, and EOF -- a scripted
    probe without ``--yes`` -- keeps the record for that and every
    remaining difference: an unanswered question declines, the standing
    doctrine.  The record's declared facts survive a weaker probe the
    same way (a login node that cannot see GPUs probes ``None``, and No
    keeps your declared 4).  ``detected_at``/``source`` follow the new
    probe: the kept values were re-CONFIRMED now, and the stamp says when
    the record was last looked at -- but a DECLARED fact kept stays
    declared, its section's ``source`` keeping ``flag`` (user, 2026-10-03,
    `configuration.md` M-6).

    Returns the record to write.
    """
    import dataclasses as _dc

    from ..scheduler.record import unread_row_words

    diffs = []                                # (name, recorded, probed, keep)
    # THE SCHEDULER IS ONE FACT -- its kind and where its commands are,
    # asked about as one block, said in words; kept, it keeps the note of
    # how it arrived, as the record has it.
    def _keep_scheduler():
        probed.scheduler = before.scheduler
        if "scheduler" in before.source:
            probed.source["scheduler"] = before.source["scheduler"]
    if before.scheduler != probed.scheduler:
        diffs.append(("scheduler", before.scheduler.said(),
                      probed.scheduler.said(), _keep_scheduler))
    for f in _dc.fields(probed.topology):
        b = getattr(before.topology, f.name)
        pv = getattr(probed.topology, f.name)
        if b != pv:
            diffs.append((
                f"topology.{f.name}", b, pv,
                lambda n=f.name, v=b: setattr(probed.topology, n, v)))
    if before.site.partition != probed.site.partition:
        diffs.append(("site.partition", before.site.partition,
                      probed.site.partition,
                      lambda: setattr(probed.site, "partition",
                                      before.site.partition)))
    # HOW THE MACHINE ENTERS ITS ENVIRONMENT is this machine's
    # molbuilder.json's, which molbuilder runs with here: copied as it
    # stands, asked nothing, and said when it changed (`configuration.md`
    # § 4, M-6).
    entered = before.env_init != probed.env_init
    if entered:
        click.echo(f"\nenv_init: copied from this machine's molbuilder.json "
                   f"-- recorded {before.env_init!r} -> {probed.env_init!r}")
    # THE THREE MEASURED FACTS THAT TRAVEL WITH A RECORD
    # (`diagnostics.local_facts`: which envs it holds, what they were built
    # for, whether its manager's `run` enters one) are asked about like
    # every other difference.
    for _f in ("conda_envs", "env_arch", "manager_run"):
        b, pv = getattr(before, _f), getattr(probed, _f)
        if b != pv:
            diffs.append((_f, b, pv,
                          lambda n=_f, v=b: setattr(probed, n, v)))
    # The reachable-domain SET is one fact -- a per-row question would ask
    # about a menu nobody composed row by row.  Its rows as the record
    # writes them, a row that is no queue among them: nothing leaves the
    # record without being shown and answered (`scheduler.md` R2; M-6).
    if before.to_dict()["domains"] != probed.to_dict()["domains"]:
        shown_b, shown_p = _domains_shown(before.domains, probed.domains)
        unread = [unread_row_words(r) for r in before.unread_domains]
        if unread:
            shown_b = (shown_b + unread if isinstance(shown_b, list)
                       else "; ".join([shown_b, *unread]))

        def _keep_domains():
            probed.domains = list(before.domains)
            probed.unread_domains = list(before.unread_domains)
        diffs.append(("domains", shown_b, shown_p, _keep_domains))

    if not diffs:
        click.echo("\nnothing else differs -- refreshing detected_at."
                   if entered else
                   "\nthe record already says this -- refreshing "
                   "detected_at only.")
        return probed

    click.echo(f"\nthe record disagrees with this probe in {len(diffs)} "
               f"place(s).  Per difference: take the probed value?  "
               f"(No keeps the record)")
    took, kept, dead = [], [], False
    for fname_, b, pv, keep in diffs:
        if yes:
            take = True
        elif dead:
            take = False
        else:
            try:
                take = click.confirm(
                    f"  {fname_}: recorded {b!r} -> probed {pv!r} -- "
                    f"take probed?", default=False)
            except click.exceptions.Abort:
                click.echo("\n  no answer -- keeping the record for this "
                           "and every remaining difference (silence is "
                           "no; --yes takes them all).")
                dead, take = True, False
        (took if take else kept).append(fname_)
        if not take:
            keep()
    # A DECLARED FACT KEPT STAYS DECLARED.  `source` is noted per section
    # (`scheduler`, `topology`, `site`, `domains`); where a kept value's
    # section was declared in the record, the new note keeps `flag`.
    for section in {name.split(".")[0] for name in kept} & set(before.source):
        was = before.source.get(section, "").split("+")
        now = probed.source.get(section) or "unknown"
        if "flag" in was and "flag" not in now.split("+"):
            probed.source[section] = ("flag" if now == "unknown"
                                      else f"{now}+flag")
    click.echo("  " + "; ".join(filter(None, [
        f"took probed: {', '.join(took)}" if took else "",
        f"kept recorded: {', '.join(kept)}" if kept else ""])))
    return probed


def _export_asks(command):
    """EVERY KIND'S EXPORT ASKS AS OPTIONS of ``command``
    (`kind_table.export_asks`, `model/datafiles.md` § 5a) -- a number's an
    option of its value, a flag's a switch, each one's help its row's
    words."""
    from ..kind_table import export_asks
    for row in reversed(export_asks()):
        flag = option_flag(row.name)
        command = (click.option(flag, row.name, is_flag=True, default=False,
                                help=row.words)
                   if row.type == "flag" else
                   click.option(flag, row.name, type=float, default=None,
                                help=row.words))(command)
    return command


@jobset_group.command("export",
                      short_help="a calculation's results, as NetCDF or as "
                                 "CSV tables")
@click.option("--format", "fmt", required=True,
              type=click.Choice(list(_EXPORT_FORMATS)),
              help="netcdf: the data files, every variable saying what it "
                   "is; csv: their tables, one per set of axes, and a "
                   "README each.")
@click.option("--to", "to", required=True, type=click.Path(file_okay=False),
              help="the folder it is written into -- never one inside the "
                   "calculation.")
@_export_asks
@_bundle_option()
def export_cmd(bundle: str, fmt: str, to: str, **given) -> None:
    """A calculation's results as they stand, written into the folder named,
    never into the calculation -- the same files a script's
    `molbuilder.postprocess.export` writes of the calculation's folder (of
    a vibration, its stage's newest run's).  What each kind's export holds,
    and what its files are named: model/datafiles.md § 5a.  What each
    kind's export asks
    beyond the form is an option below, its words its row's in the kind
    table.  What is there already under the export's name is refused before
    anything is composed, naming it; what the export holds without is said,
    a note line each."""
    from ..calculation_export import export_into
    from ..units import size_words
    calc = _calc_of(bundle)
    # THE ONE ROAD TO AN EXPORT ON DISK, the script's too
    # (`calculation_export.export_into`): each refusal a ValueError, the
    # export's own (`ExportError`) one too, in the flags' spelling.
    try:
        got = export_into(calc, to, fmt=fmt, given=given,
                          spell=option_flag)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from None
    n = len(got.files)
    click.echo(f"wrote {got.path} ({size_words(got.size)}"
               + ("" if got.single else f", {n} file{'s' if n != 1 else ''}")
               + ")")
    for line in got.said:
        click.echo(f"note: {line}")


@jobset_group.command("scratch",
                      short_help="the engine's scratch a calculation's runs "
                                 "hold -- listed; --empty removes it")
@click.option("--empty", is_flag=True,
              help="remove it from every run that is not queued or running, "
                   "after one question naming how many files and how much.")
@click.option("--yes", "-y", "auto_yes", is_flag=True,
              help="answer that question yes in advance.")
@_bundle_option()
def scratch_cmd(bundle: str, empty: bool, auto_yes: bool) -> None:
    """The engine's scratch a calculation's runs hold -- the files the
    engines' vocabularies name scratch (TranSIESTA's leads' Green's
    functions, `*.TSGFL` / `*.TSGFR`; an optical call's breakdown by
    transition, `*.contrib.EPSIMG`): recomputed by every run, never
    carried, never saved by a checkpoint.  A transport run's walk empties
    its scratch folder as it ends; what a run leaves behind stays until
    emptied here.  Listed with each file's stage and size; ``--empty``
    removes them from every run not queued or running, after one question."""
    from ..units import size_words
    from .ask import confirm
    from .commands import command
    from .runstatus import scratch_answer
    calc = _calc_of(bundle)
    base = Path(calc.base)
    answer = scratch_answer(calc)
    if not answer.found:
        click.echo(f"no engine scratch in {base}.")
        return
    click.echo("the engine's scratch its runs hold (never saved):")
    for f in answer.found:
        click.echo(f"  {f.stage or '-':<14} {size_words(f.size):>10}  "
                   f"{f.path.relative_to(base)}")
    click.echo(f"  {len(answer.found)} file(s), "
               f"{size_words(sum(f.size for f in answer.found))}")
    # A RUN GOING KEEPS ITS SCRATCH, each said with why (`scratch_answer`).
    for f, why in answer.kept:
        click.echo(f"  kept: {f.path.relative_to(base)} -- {why}")
    if not empty:
        if answer.free:
            click.echo("to remove it from every run not queued or running:"
                       "\n    " + command("scratch", base=base,
                                         flags=("--empty",)))
        return
    if not answer.free:
        click.echo("nothing to remove.")
        return
    go = answer.free
    size = sum(f.size for f in go)
    said = confirm(f"about to remove {len(go)} file(s), {size_words(size)}:",
                   auto_yes=auto_yes, question="remove them?", default=False,
                   unanswered="nothing removed")
    _ledger(base, "scratch", "question",
            about="remove the engine's scratch", answer=said.words)
    if not said.asked:
        raise click.ClickException(
            "nobody to ask, and no --yes: nothing was removed.")
    if not said.yes:
        click.echo("nothing was removed.")
        return
    # A FILE GONE SINCE IT WAS LISTED is passed over, and what was removed
    # is what is said.
    gone, freed = [], 0
    for f in go:
        try:
            f.path.unlink()
        except FileNotFoundError:
            continue
        gone.append(str(f.path.relative_to(base)))
        freed += f.size
    _ledger(base, "scratch", "emptied", bytes=freed, files=gone)
    click.echo(f"removed {len(gone)} file(s), {size_words(freed)}.")


@jobset_group.command("machines",
                     short_help="list the machine records prep can target")
def cmd_machines() -> None:
    """Which machines a calculation can be prepared FOR, and where each lives.

    The answer to *"did the record I copied over actually arrive, and does it
    parse?"*.

    Prints the same list `GET /api/task-setup/machines` serves, from the same
    function, so the terminal and the tab cannot disagree.  An unreadable
    record is PRINTED and marked, never skipped: the user wrote it, and a
    silently-dropped record looks exactly like one that was never copied.

    The path is shown because it is the destination of the copy -- a record
    written on the cluster by ``probe --write --name sol`` is carried here by
    copying it to the path this command prints.
    """
    from molbuilder.scheduler import (known_machines, choice_required,
                                        environments_dir)
    machines = known_machines()
    for m in machines:
        mark = " " if m["readable"] else "!"
        name = m["name"] + ("" if m["kind"] == "target" else "  [local]")
        click.echo(f"{mark} {name:24} {m['summary']}")
        click.echo(f"    {m['path']}")
        if m["readable"] and m["detected_at"]:
            click.echo(f"    measured {m['detected_at']}")
    named = [m for m in machines if m["kind"] == "target"]
    click.echo("")
    if not named:
        # THE NAME IS THE PERSON'S, so it is asked for in words -- a
        # `<name>` in a command is a redirect to bash.
        click.echo("No named targets yet.  To prepare for another machine, "
                   f"run `{JOBSET_PROG} probe --write --name` on THAT "
                   "machine with the name you will prep it by (`--target`), "
                   "then copy the file it writes into:\n    "
                   f"{environments_dir()}/")
    elif choice_required(machines):
        # NAME THE LOCAL SPELLING HERE TOO, so the reader has a name to type
        # for the box in front of them (`record.LOCAL_TARGET`).
        from ..scheduler.record import LOCAL_TARGET
        # ONLY BEFORE THE FIRST PREP: a calculation that holds its snapshot
        # has its answer, and is asked nothing (`record.machine_for`'s C1).
        click.echo("More than one machine could be meant, so a calculation's "
                   "first `prep` asks which, with `--target` (being asked "
                   "costs one flag; being given the wrong one costs a queue "
                   "wait); once prepared, it keeps the record it took.")
        click.echo(f"    --target {LOCAL_TARGET}   # this machine")


@jobset_group.command("probe",
                     short_help="record a machine's capability -> "
                                f"{MACHINE_RECORD_FILE} (--name for a cluster "
                                "you prep FOR)")
@click.option("--write", "do_write", is_flag=True, default=False,
              help="write the probed record (shows a diff + confirms).")
@click.option("--name", default=None, metavar="NAME",
              help="write THIS machine's record as environments/NAME.json, "
                   "the name another machine preps it by.  The probe always "
                   "measures the machine it runs on: run its `probe --write "
                   "--name sol` on Sol's login node, copy the file it writes "
                   "to the directory its `machines` prints, and its `prep "
                   "task --target sol` sizes for Sol from there (the lines "
                   "as typed: this command's help).  Without it the "
                   f"record is this machine's own {MACHINE_RECORD_FILE}.")
@click.option("--yes", is_flag=True, default=False,
              help="with --write: take every probed value without asking "
                   "(scripts).  Without it, each difference against an "
                   "existing record is asked about, and silence keeps the "
                   "record.")
@click.option("--set", "sets", multiple=True, metavar="KEY=VALUE",
              help="declare a fact the probe cannot see where it runs "
                   "(M-1's declared door): a topology fact -- e.g. a login "
                   "node whose compute nodes hold the GPUs: --set "
                   "gpus_per_node=4 -- or where one of the scheduler's "
                   "commands is, for a site's own wrapper: --set "
                   "scheduler.submit=PATH.  Repeatable; wins over "
                   "detection; the record's source says 'flag'.")
@click.option("--scheduler", "scheduler_flag", default=None,
              type=click.Choice(list(scheduler_kinds())),
              help="name the scheduler's kind instead of detecting it "
                   "(source 'flag'); its commands are still looked for on "
                   "PATH (scheduler/kinds.toml).")
@_acting("probe")
def cmd_probe(do_write: bool, name, yes: bool,
                        sets, scheduler_flag) -> None:
    """Record what a machine IS -- cores, GPUs, scheduler, and on a cluster
    every (partition, QoS) you may actually submit to, with its time limit.

    \b
    TWO USES, and the second is the one people miss:
      molbuilder jobset probe --write               # the machine you are ON
      molbuilder jobset probe --write --name sol    # a cluster you prep FOR

    The named form answers *"I describe calculations on my laptop and run them
    on Sol"*.  Run the first line ON Sol's login node, copy the file it
    writes to the directory the second prints here, and the third sizes for
    Sol from anywhere:

        molbuilder jobset probe --write --name sol
        molbuilder jobset machines
        molbuilder jobset prep task --target sol

    **Without it, a bench prepared on a laptop is measured against the
    laptop's cores and queues, silently** -- which is the whole reason named
    records exist.

    The unnamed form writes ``environment.json`` at the machine scope, so one
    probe serves every calculation here.

    **Facts only** -- M-1: a probe never chooses on your behalf.  Which queue
    a job uses is that job's own statement: --domain, its run card's
    `domain`, or `allocation.domain` (a benchmark: --domain, its
    `bench_allocation.domain`, or `allocation.domain`).
    What the probe cannot see is declared to it: --set, --scheduler.  How a
    shell enters an environment here is copied from this machine's
    molbuilder.json (`env_init`), into whichever record it writes.

    Run it on a login node for a cluster; on a workstation it records the same
    shape with no domains, rather than refusing.
    """
    import getpass
    from datetime import datetime, timezone

    from ..scheduler import (machine_scope_path, read_environment,
                             write_environment)

    user = getpass.getuser()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # The DECLARED half of M-1, typed by the schema itself: a fact the probe
    # cannot see where it runs (the ordinary case: a login node whose compute
    # nodes hold the GPUs) arrives by flag and wins over detection, and the
    # record's source says so.  An unknown key or a mistyped value is
    # refused by name -- a silently-dropped declaration is a decision the
    # user wrote down and nobody obeyed.
    from ..scheduler import topology_field_types
    from ..scheduler.kinds import ROLES
    types = topology_field_types()
    overrides, commands = {}, {}
    for s in sets:
        key, sep, raw = s.partition("=")
        if not sep:
            raise click.ClickException(
                f"--set takes KEY=VALUE, got {s!r}")
        if key.startswith("scheduler."):
            # WHERE ONE OF THE SCHEDULER'S COMMANDS IS (M-2): a site's own
            # wrapper, or a command not on PATH where the probe runs.
            role = key[len("scheduler."):]
            if role not in ROLES:
                raise click.ClickException(
                    f"--set knows no scheduler command {role!r} -- it knows "
                    f"{', '.join(f'scheduler.{r}' for r in ROLES)}")
            if not raw.strip():
                raise click.ClickException(f"--set {key}: names no command")
            commands[role] = raw.strip()
            continue
        if key not in types:
            raise click.ClickException(
                f"--set knows no topology field {key!r} -- it knows "
                f"{', '.join(sorted(types))}, and "
                f"{', '.join(f'scheduler.{r}' for r in ROLES)}")
        try:
            overrides[key] = types[key](raw)
        except ValueError:
            raise click.ClickException(
                f"--set {key}: {raw!r} is not {types[key].__name__}")
    from ..scheduler.record import LOCAL_TARGET
    if name == LOCAL_TARGET:
        # RESERVED: `--target this` means the box you are on, so a record by
        # that name would make the flag ambiguous -- and it is the one name
        # whose meaning nothing can override.  Refused with what else was
        # typed, before anything is probed.
        raise click.ClickException(
            f"{LOCAL_TARGET!r} is reserved: `--target {LOCAL_TARGET}` "
            f"already means this machine, so a record called that could "
            f"never be prepared for.  Give it the machine's own name (`--name "
            f"sol`); this machine's own record needs no --name at all.")

    # HOW A SHELL ENTERS AN ENVIRONMENT HERE IS REQUIRED, stated in this
    # machine's molbuilder.json (`configuration.md` § 4; user, 2026-10-03:
    # "error when no env_init is present. this is required explicitly").
    # Every record carries the copy and every prep for the machine reads it,
    # so a record is never written without one -- nor keeps one from before.
    from ..runtime_config import get_env_init, machine_config_path
    declared = get_env_init()
    if do_write and not declared.get("activation"):
        raise click.ClickException(
            f"this machine's molbuilder.json ({machine_config_path()}) states "
            f"no `env_init.activation` -- how a shell enters an environment "
            f"here, which every record this probe writes carries and every "
            f"prep for this machine reads.  It is "
            f"required: `{_hints.fix_cmd('init-config')}` asks for it, or state "
            f"it in that file; then probe again.")

    # THE PROBE OF THIS MACHINE -- the node, the facts that travel with its
    # record (THIS machine's `env_init`, declared in its molbuilder.json and
    # copied into whichever record this writes, this machine's or a named
    # one: user, 2026-10-02 -- required, and checked above), its queues --
    # the one probe `envs init-config` seeds this machine's record through
    # too, so the two cannot disagree about what this machine is.
    from ..diagnostics import probe_this_machine
    try:
        env, notes, summary = probe_this_machine(
            declared, now_iso=now, user=user, overrides=overrides or None,
            scheduler_override=scheduler_flag, commands=commands)
    except ValueError as exc:
        # A SCHEDULER THAT CANNOT BE RECORDED -- a kind with a queue whose
        # submit command is neither found nor declared, or commands named
        # for a kind with none (`record.Scheduler`).
        raise click.ClickException(str(exc)) from None
    if summary:
        click.echo(summary)

    # A named target is a record ABOUT another machine, kept beside this
    # machine's rather than replacing it (P2): a workstation holds both its own
    # capability and the cluster's, and `prep --target NAME` says which.
    # WHICH FILE, asked for -- not a directory plus a re-spelled name.
    # ITS FOLDER FROM ITS OWNER, never climbed off the file (A11).
    if name:
        from ..scheduler import named_environment_path
        from ..scheduler.record import environments_dir
        record, folder = named_environment_path(name), environments_dir()
    else:
        from ..config_dir import config_dir
        record, folder = machine_scope_path(), config_dir()
    # THE COPY IS WHOLE (user, 2026-10-02: "simply a copy"): a preamble
    # removed from molbuilder.json leaves the record too, asked about like
    # every other difference.
    before = read_environment(record)

    t = env.topology
    click.echo(f"\nMachine: scheduler={env.scheduler.said()}"
               f"  cores/socket={t.cores_per_socket}  sockets={t.sockets}"
               f"  gpus/node={t.gpus_per_node}  gpu={t.gpu_type or '-'}"
               f"  mem={t.mem_total_gb or '-'} GB")
    if env.domains:
        click.echo("\nReachable domains (a job names one: its "
                   "allocation.domain, or prep --domain):")
        for d in env.domains:
            click.echo(f"  {d.name:<10} <= {str(d.max_time):<12} "
                       f"{d.partition}/{d.qos or '-'}")
    if notes:
        click.echo("\nNotes / assumptions (read before --write):")
        for n in notes:
            click.echo(f"  - {n}")

    if not do_write:
        # THE LINE THAT WRITES WHAT WAS SHOWN, its flags as typed
        # (`job-system.md` § 5.3).
        import shlex
        again = (probe_command(name)
                 + "".join(f" --set {shlex.quote(s)}" for s in sets)
                 + (f" --scheduler {scheduler_flag}" if scheduler_flag else "")
                 + (" --yes" if yes else ""))
        click.echo(f"\n(dry run -- nothing written.  To record this in "
                   f"{record}:)\n    {again}")
        return

    if before is None:
        # Nothing to clobber: one consent creates the record -- unless a file
        # IS there and does not read, which is said, never treated as absent
        # (`read_environment` answers both with `None`; `--yes` skips the
        # question, never this line).
        dest = record
        if dest.exists() and not dest.is_file():
            # NOT A FILE AT ALL -- a directory: a record cannot replace it,
            # and the write would end in a traceback (the fix-6 review).
            raise click.ClickException(
                f"{dest} is there and is not a file -- move it aside, and "
                f"probe again.")
        there = dest.exists()
        if there:
            from ..scheduler.record import why_unread
            click.echo(f"\n{dest} is there and does not read -- "
                       f"{why_unread(dest)} -- writing replaces it.")
        if not yes:
            try:
                ok = click.confirm("Replace it with this record?" if there
                                   else f"Write this record to {dest}?",
                                   default=False)
            except click.exceptions.Abort:
                click.echo("\n  no answer -- nothing written "
                           "(silence is no).")
                return
            if not ok:
                click.echo("  nothing written.")
                return
    else:
        env = _probe_consent_merge(before, env, yes=yes)
    # 0700, through the one creator: `jobset probe --write` is the FIRST
    # command the seeded `environments/README` tells a person to run on a
    # target, so it may create the config directory every later secret lands in.
    from ..config_dir import ensure_private_dir
    ensure_private_dir(folder)
    path = write_environment(env, record)
    if name:
        click.echo(f"wrote {path}\n"
                   f"  prep for that machine with `--target {name}`, "
                   f"wherever this record is copied.")
    else:
        click.echo(f"wrote {path}\n"
                   f"  `prep` snapshots it into each calculation; what you "
                   f"WANT from this machine stays in molbuilder.json.")
