"""Materialize engine — turn a :class:`JobSet` into on-disk per-job
directories (docs/execution/job-system.md; naming: job-contracts § 6.3).

It writes folders and files, and decides nothing about schedulers or
engines (a run's state comes from its caller, ``state`` and ``detail``,
and from a run handle's, `runs.state_of`).  For each
job it creates the folder `naming.job_dir_names` assigns -- a stage's
``<NN>_<name>/``; a trial's run, ``<NN>_<name>/bench/bench-<point>/run-0/``,
by the one opener (:func:`open_run`) -- and copies in, as real files, the
static ``shared`` package (`project-layout.md` § 1.0: a run directory holds
everything it runs from); a deck is rendered into its folder by prep.
"""

from __future__ import annotations

from .model import KIND_SWEEP

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .. import calcdirs, runfiles, runrecord
from .model import JobSet, warm_carry
from .naming import job_dir_names, open_container, stamp_containers
from ..paths import (FIRST_ATTEMPT, attempt_dir, attempt_index, attempts_in,
                     bench_containers_in as _bench_containers_in)

def sweep_set_dirs(bundle) -> "List[Path]":
    """Every folder a SWEEP's plan can lie in, in this calculation -- the
    bench containers the layout declares (`paths.bench_containers_in`, the
    search counterpart of `paths.bench_container`, which names where a
    sweep's state goes), in order.  Whether a folder holds a plan, and
    whether it is a sweep's, is the plan's door's answer (`JobSet.of`,
    `architecture.md` A16); nothing is read here.
    """
    base = Path(bundle)
    return [base / rel for rel, _tok in _bench_containers_in(base)]


def bench_stage_of(folder) -> "Optional[str]":
    """The stage a sweep measures, by its name -- read off where the sweep
    lives (`calcdirs.where`): the benchmark ``folder`` is, or the one its
    trial is in.  A refusal or a status names the stage's
    own verbs with it, never a ``<stage>``.  ``None`` for a sweep in no
    stage's benchmark -- a hand-built one."""
    from ..identity import command_stage
    at = calcdirs.where(folder)
    if at.stage is None or (at.what != calcdirs.BENCHMARK
                            and at.trial is None):
        return None
    return command_stage(at.stage)


def bench_owner(folder) -> "Optional[Tuple[Path, str]]":
    """``(calculation folder, stage name)`` when ``folder`` IS a stage's
    benchmark -- ``<NN>_<stage>/bench``, by where it is (`calcdirs.where`) --
    else
    ``None``.  A sweep's own job-set names its trials from the calculation,
    so a reader standing in its container reads them from there."""
    from ..identity import stage_name
    at = calcdirs.where(folder)
    if at.what != calcdirs.BENCHMARK:
        return None
    return at.root, stage_name(at.stage)


@dataclass(frozen=True)
class ScratchFile:
    """One file of an engine's scratch a calculation's runs hold -- its
    stage, where it lies, its size in bytes, and the run it lies in
    (`paths.run_folder_of`; ``None`` for a file in a stage's folder, outside
    its runs)."""
    stage: str
    path: Path
    size: int
    run: Optional[Path] = None


def scratch_in(calc) -> List[ScratchFile]:
    """AN ENGINE'S SCRATCH a calculation's runs hold (`job-system.md`
    § 5.3, *scratch*): every file the one answer names scratch
    (`warmfiles.is_scratch`, which the checkpoint asks too) below each
    stage's folder (`Calculation.homes`: a prepared stage's as its plan
    names it, one since removed from the description among them), the
    stores and every dot-folder left out.  What `jobset scratch` lists and
    empties; it reads names and sizes, never a file, and a file gone while
    it looks is passed over."""
    from ..paths import run_folder_of
    from ..warmfiles import is_scratch
    base = Path(calc.base)

    def under(folder: Path):
        for here, dirs, files in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(files):
                path = Path(here) / name
                if is_scratch(name) and not path.is_symlink():
                    try:
                        yield path, path.stat().st_size
                    except FileNotFoundError:
                        continue
    found = []
    for home in calc.homes():
        for p, size in under(home.dir):
            run = run_folder_of(p.relative_to(base))
            found.append(ScratchFile(home.name, p, size,
                                     base / run if run is not None else None))
    return found


def materialize(jobset: JobSet, base_dir, plan=None, *,
                only=None) -> List[Path]:
    """Create each job's directory under ``base_dir`` with its copies --
    the jobs named in ``only`` (a set of job names), or every job.

    Returns the list of created job directories (in JobSet order).  Idempotent:
    a copy already there is kept, never written twice.  Raises
    ``ValueError`` if the JobSet is structurally invalid (so a bad carry /
    duplicate name can't produce a broken tree).

    ``plan`` (`jobset.planned.Plan`) receives the folders and copies instead
    of the disk, and is read for the files it already holds -- `prep`
    decides everything before it writes (`job-system.md` § 5.0); without one
    they are written now.
    """
    errors = jobset.validate()
    if errors:
        raise ValueError(
            "cannot materialize an invalid JobSet:\n  - "
            + "\n  - ".join(errors))
    from .planned import Plan
    own = plan is None
    plan = Plan() if own else plan
    base = Path(base_dir)
    created: List[Path] = []
    dirs = job_dir_names(jobset)
    for job in jobset.jobs:
        if only is not None and job.name not in only:
            continue
        # A TRIAL RUNS IN ITS RUN, ``bench-<point>/run-0`` -- a benchmark
        # is prepared once and each trial launched once (`project-layout.md`
        # § 1.5a), opened by the one opener.
        d = base / dirs[job.name]
        if jobset.kind == KIND_SWEEP:
            d = open_run(base, trial_run(d), plan)
        else:
            plan.folder(d)
        created.append(d)
        # The static package arrives as REAL COPIES (user, 2026-08-24;
        # `project-layout.md` § 1.0: the run directory "holds everything",
        # and a symlink holds nothing).  The deck is not in this list: it is
        # born in the directory, so there is no root copy to reach for.
        for fname in list(jobset.shared):
            src = base / fname
            dst = d / os.path.basename(fname)
            if not plan.is_file(src):
                continue          # prep's own missing-input gates report it
            if not plan.is_file(dst):
                plan.copy(src, dst)
        # NOTHING ELSE IS LINKED IN: what a stage continues from is a real
        # file COPIED by `prepare_attempt` from the attempt you name
        # (project-layout.md 1.6).
    if own:
        plan.carry_out()
    return created


# --------------------------------------------------------------------- #
#  Runs -- a folder per launch of a stage or a trial, ``run-<n>/``        #
#  (``attempt`` in the code; project-layout.md § 1.6.1)                  #
# --------------------------------------------------------------------- #


def latest_attempt(stage_dir: Path) -> Optional[Path]:
    """The newest run under ``stage_dir``, or ``None`` if there are none.

    **Where a stage's or a trial's state actually is.**
    `project-layout.md` § 1.5, *Where a run happens*: inside the run
    directory, where everything the run writes is created in place, because
    the wrapper is invoked there.  So anything asking *what happened to this
    stage?* asks here (§ 1.5a: every reader asks this one function), and
    ``None`` when no run is opened.

    This is a layout question, so it is answered in the layout layer rather
    than by each observer working out where to look.
    """
    ns = attempts_in(stage_dir)
    return attempt_dir(stage_dir, ns[-1]) if ns else None


def newest_launched(container: Path) -> Optional[Path]:
    """THE NEWEST LAUNCHED RUN of the stage or the trial in ``container`` --
    the newest ``run-<n>`` when its launch record is there, else the one
    before it -- or ``None`` before its first launch.  THE ONE RULE every
    question of *launched* asks (whether it ever was, which run a launch
    again continues, whether its newest run is still open to fill): only
    the newest run can be unlaunched -- prep's, or one a refused send opened
    -- since a run is opened only when the one before it was launched
    (`project-layout.md` § 1.6.2).  A record that does not read raises, as
    the one door does (`runrecord.launch_record`)."""
    ns = attempts_in(container)
    if not ns:
        return None
    last = attempt_dir(container, ns[-1])
    if runrecord.launch_record(last) is not None:
        return last
    return attempt_dir(container, ns[-2]) if len(ns) > 1 else None


def runs_launched(container: Path) -> int:
    """How many runs of the stage in ``container`` were launched.  A run is
    one launch -- a swept rung's too, its points inside it
    (`engines/transport.md` § 2a.11) -- and only the newest can be unlaunched
    (:func:`newest_launched`), so it alone may not count.  A record that does
    not read raises, as the one door does."""
    ns = attempts_in(container)
    if not ns:
        return 0
    return len(ns) - (newest_launched(container)
                      != attempt_dir(container, ns[-1]))


def trial_run(trial: Path) -> Path:
    """A TRIAL'S ONE RUN, ``bench-<point>/run-0``, of its folder ``trial``
    -- a trial is prepared once and launched once (`project-layout.md`
    § 1.5a)."""
    return attempt_dir(Path(trial), FIRST_ATTEMPT)


def resolve_attempt(stage_dir: Path, *, base: Path
                    ) -> Tuple[Path, bool, Optional[Path]]:
    """The run to prepare into, whether it is a fresh one, and the unlaunched
    run it stands in for -- to be taken out whole, so the newest run stays
    the one that may be unlaunched (:func:`newest_launched`) -- or ``None``.

    The newest run is REUSED when it has not been launched -- the one prep
    opened, which `launch` then runs -- and the next is opened only when it
    has (:func:`newest_launched`): what a launch of a stage again opens
    (`job-system.md` § 5.4).  A run's number is never one used before
    (`project-layout.md` § 4.3): a FRESH run is numbered past the newest run
    present and past every run a saved state of the calculation at ``base``
    ever held (`checkpoint.Repo.files_ever_held`) -- a restore to a state
    that never held `run-2` takes that folder away, and the next launch
    opened `run-2` again; and an unlaunched run is not
    reused when a saved state holds it launched -- a redo restores a state
    whose run was prepared, not launched, while a later state holds it
    launched.  A record that does not read raises, as
    the one door does.
    """
    from ..checkpoint import Repo
    from ..runfiles import LAUNCH_RECORD_FILE
    files = Repo(str(base)).files_ever_held(stage_dir)
    held = {n for n in (attempt_index(f.split("/", 1)[0]) for f in files)
            if n is not None}
    launched_then = {f.split("/", 1)[0] for f in files
                     if f.split("/", 1)[1:] == [LAUNCH_RECORD_FILE]}
    last = latest_attempt(stage_dir)
    unlaunched = last is not None and newest_launched(stage_dir) != last
    if unlaunched and last.name not in launched_then:
        return last, False, None
    present = () if last is None else (attempt_index(last.name),)
    used = (*present, *held)
    return (attempt_dir(stage_dir, max(used) + 1 if used else FIRST_ATTEMPT),
            True, last if unlaunched else None)


def job_folder(calc, job) -> Path:
    """``job``'s folder, as its plan names it (`naming.job_dir_names`) --
    where its runs are, the folder launch's own gate asks (R-L28).  ``calc``
    is the calculation as the verb read it (A16)."""
    return Path(calc.base) / job_dir_names(calc.jobset)[job.name]


def launched_run(calc, job) -> Optional[Path]:
    """``job``'s newest launched run (:func:`newest_launched`) -- or
    ``None`` before its first launch.  ``calc`` is the calculation as the
    verb read it (A16): its plan.  A record that does not read raises, as
    the one door does (`runrecord.launch_record`)."""
    return newest_launched(job_folder(calc, job))


def ever_launched(calc, job) -> bool:
    """Whether ``job``'s stage has been launched -- a run of it was
    (:func:`launched_run`)."""
    return launched_run(calc, job) is not None



@dataclass(frozen=True)
class Attempt:
    """One run of a stage (``run-<n>/``): its folder, and what was put in
    it -- the stage's own files (``brought``) and what it continues from,
    one hand-over (``hand``, ``None`` when it takes nothing).  ``fresh`` is
    False when a run never launched was **reused** rather than opened
    (:func:`resolve_attempt`)."""
    stage:          str
    dir:            Path
    fresh:          bool
    brought:        List[str]
    hand:           Optional["HandOver"] = None

    @property
    def copied(self) -> List[str]:
        """The files it took from the run it continues from."""
        return self.hand.names_taken if self.hand is not None else []


def open_run(base, run_dir, plan) -> Path:
    """THE ONE OPENER OF A RUN FOLDER (`project-layout.md` § 1.6.2): a
    stage's attempt (:func:`prepare_attempt`, a bias point's included) and a
    benchmark trial's run.  It makes the folder and every
    directory above it down from the calculation root, and says what each is
    (§ 1.4a, invariant 6b): each above a container, the run a run.  The root
    says itself, through its description, and gets no record.

    ``plan`` receives the folders and the stamps, as :func:`materialize`'s
    copies.  Returns ``run_dir``."""
    base, run_dir = Path(base), Path(run_dir)
    plan.folder(run_dir)
    stamp_containers(base, run_dir.parents, plan)
    calcdirs.record(run_dir, role=calcdirs.RUN, root=base, plan=plan)
    return run_dir


def open_scratch(base, folder, plan) -> Path:
    """Make a run's scratch folder -- a device run's ``tsgf/``, the engine's
    scratch of the run above it (`engines/transport.md` § 2a.11) -- and say
    what it is (`calcdirs.SCRATCH`, invariant 6b): the run door and the
    Results sidebar read the role, and the checkpoint keeps the marker, so a
    restore brings the folder back empty.  Returns ``folder``."""
    base, folder = Path(base), Path(folder)
    plan.folder(folder)
    calcdirs.record(folder, role=calcdirs.SCRATCH, root=base, plan=plan)
    return folder


def bring_files(calc, job, src_dir, run, plan, *,
                planned: bool = False) -> List[str]:
    """Copy into ``run`` what it runs from -- the deck and the files that
    travel beside it (its wrappers, the bundles) from ``src_dir`` alone,
    where prep rendered them (the stage's folder, or a swept point's) or
    the run's own copy of them (a container's, for a point the job plans);
    then the calculation's shared package, ``src_dir``'s copy, else the
    calculation's root.  COPIED, never linked
    (`project-layout.md` § 1.0: the run directory "holds everything"; a
    synced-back bundle's links would dangle).  Returns what was brought.
    ``calc`` is the calculation as the verb read it (A16): its plan, and
    the kind whose deck it is.

    ONE COPY STEP for every run folder: a stage's attempt
    (:func:`prepare_attempt`) and a swept run's point
    (:func:`open_sweep_run`) -- and for the run's copy a container keeps of
    its planned points' files, and a planned point opened again from it --
    ``planned``: what is a planned point's own alone, never the run's
    programs, which it runs from the container's copy
    (`runfiles.beside_the_deck`, ``planned``; `runs-of-points.md` § 1.2,
    *What a planned point's folder holds*)."""
    base, src_dir, run = Path(calc.base), Path(src_dir), Path(run)
    from .planned import bring
    # WHAT TRAVELS BESIDE THE DECK, as its prep listed it (`Job.beside_deck`:
    # the bundles, a charged SIESTA deck's post-run script, the run script,
    # the header, a call's coordinates file, then the bundle of its kind's
    # steps) -- a
    # folder holding none of one brings none.  A job an older molbuilder
    # prepared states none, and launch refuses it before a run is opened
    # (`submit`, `Job.older_prep_words`).
    if planned:
        from ..runfiles import beside_the_deck
        beside = beside_the_deck(str(calc.task.engine),
                                 str(calc.task.calculation), None,
                                 calc.home(job.name).names, planned=True)
    else:
        beside = job.beside_deck
    names_ = [job.script, *beside]
    # THE ONE COPY STEP (`planned.bring`), in two, as a vibration call's
    # folder is filled (`spectra.siesta_vibration`): the deck and what
    # travels beside it from where prep rendered them alone -- one prep did
    # not write there is not this run's, and is never taken from the root
    # instead; then the shared package, prep's copy there, else the
    # calculation's root.
    return (bring(plan, names_, into=run, from_dir=src_dir)
            + bring(plan, list(calc.jobset.shared), into=run, from_dir=src_dir,
                    also=(base,)))


@dataclass(frozen=True)
class SweepRun:
    """A run of points' run (`execution/runs-of-points.md` § 2.4): its
    folder, its prepared points in the listing order --
    ``[(run-<n>/<point>, point)]`` (`PointsOf.rung_points`) -- and whether
    it is a fresh one (``False``: the unlaunched run prep opened,
    reused)."""
    stage:  str
    dir:    Path
    points: List[Tuple[Path, object]]
    fresh:  bool


def open_sweep_run(calc, stage_name: str, *, plan) -> SweepRun:
    """Open a swept stage's run -- ``run-<n>/`` -- and in it each point's
    folder, holding copies of that point's prepared files (its deck, run
    script and the shared package; :func:`bring_files`), each container its
    kind declares, holding copies of its planned points' prepared files the
    same way, and the run's scratch folder where the rung keeps one.  ``points`` is the listing
    order (frames outer); the walk runs them round by round
    (`engines/transport.md` § 2a.11).  The run is the
    stage's newest when it has not been launched -- reused, and emptied
    whole first (:func:`empty_run`) -- else the next (a launch again,
    `job-system.md` § 5.4, *A stage launched again*).  Each point
    folder is a run folder (`open_run`); the run above them is their
    container.  What the
    points take from upstream is the caller's (launch's gather), and what
    each starts from the walk's."""
    from .planned import bring
    from .points import points_of
    jobset, base, task = calc.jobset, Path(calc.base), calc.task
    job = jobset.job(stage_name)
    stage_dir = job_folder(calc, job)
    run, fresh, stale = resolve_attempt(stage_dir, base=base)
    if stale is not None:
        empty_run(stale, plan)
        plan.remove_folder(stale)
    # THE RUNG'S PREPARED POINTS, by its kind's declaration (`jobset.points`),
    # its records as this plan holds them -- a prep composing the junction
    # in the same plan has not written its record yet -- each one whose deck
    # prep wrote: a point the description gained since is not opened
    # (`job-system.md`: what prep wrote is sent as it is).
    declared = points_of(task)
    deck = Path(job.script).name
    place = calcdirs.RunPlace.of(run)
    sources = dict((pt, place.prepared(pt.prepared)) for pt in declared
                   .rung_points(calc, stage_name, read=plan.read_text)
                   if plan.is_file(place.prepared(pt.prepared) / deck))
    points = [(place.point(pt.rel), pt) for pt in sources]
    if not fresh:
        empty_run(run, plan)
    for pdir, pt in points:
        open_run(base, pdir, plan)
        bring_files(calc, job, sources[pt], pdir, plan)
    # THE CONTAINERS THE RUN HOLDS FOR ITS PLANNED POINTS, by its kind's
    # declaration (`points.PointsOf.containers`, `execution/runs-of-
    # points.md` § 1.1): a vibration's optical calls'
    # (`engines/vibration-siesta-run.md` § 2) -- EACH KEEPING ITS OWN COPY of
    # the files its points run from, its prepared folder's, by the one copy
    # step: a point planned while the run goes, or opened again by a later
    # launch, is filled from the run's copy, never from the stage, which a prep
    # may have written again since (`job-request.md` § 5: a run holds its own
    # copy of what it ran with).
    for c in declared.containers(calc, stage_name):
        container = place.point(c.point.rel)
        open_container(base, container, plan)
        source = place.prepared(c.point.prepared)
        if plan.is_file(source / deck):
            bring_files(calc, job, source, container, plan)
    # THE RUN'S SCRATCH FOLDER, opened with the run (`engines/transport.md`
    # § 2a.11): the rung declares it (`Job.scratch_dir`).
    if job.scratch_dir:
        open_scratch(base, place.scratch(job.scratch_dir), plan)
    bring(plan, [runfiles.PLUGINS_FILE], into=run, from_dir=stage_dir)
    return SweepRun(stage=stage_name, dir=run, points=points, fresh=fresh)


def empty_run(run, plan) -> List[str]:
    """A run never launched, emptied whole -- every file in it and every
    folder below it -- for the prep or the launch that fills it again
    (`job-system.md` § 5.0, 2a: *its first run emptied of anything put
    there before*; a run a refused send opened, § 6.0 step 4).  A link is
    removed, never followed.  Returns the paths taken out, from ``run``."""
    run = Path(run)
    out: List[str] = []
    for here, dirs, files in os.walk(run, topdown=False):
        here = Path(here)
        for name in sorted(files):
            plan.remove(here / name)
            out.append(str((here / name).relative_to(run)))
        for name in sorted(dirs):
            d = here / name
            if d.is_symlink():
                plan.remove(d)
            else:
                plan.remove_folder(d)
            out.append(str(d.relative_to(run)) + "/")
    return out


def empty_old_points(stage_dir, points, plan, *, keep=()) -> List[str]:
    """A swept rung prepared again: the folders prep rendered below its
    stage for points the description no longer holds, taken out whole --
    its files rendered again (`job-system.md` § 5.0, 2a).  ``points`` are
    the points prepared now (``Point.rel``); a run folder (``run-<n>``) and
    the folders ``keep`` names -- the stage's benchmark container, the walk
    a launch writes -- are never touched.  Returns the folders taken out,
    from ``stage_dir``."""
    stage_dir = Path(stage_dir)
    wanted = {str(Path(r)) for r in points}
    above = {str(parent) for r in wanted for parent in Path(r).parents
             if str(parent) != "."}
    out: List[str] = []

    def gone(folder: Path) -> None:
        empty_run(folder, plan)
        plan.remove_folder(folder)
        out.append(str(folder.relative_to(stage_dir)) + "/")

    def walk(folder: Path) -> None:
        for d in sorted(p for p in folder.iterdir()
                        if p.is_dir() and not p.is_symlink()):
            rel = str(d.relative_to(stage_dir))
            if folder == stage_dir and (attempt_index(d.name) is not None
                                        or d.name in keep):
                continue
            if rel in wanted:
                continue
            if rel in above:
                walk(d)
            else:
                gone(d)

    if stage_dir.is_dir():
        walk(stage_dir)
    return out


#: A hand-over's two records (`job-system.md` § 5.4): the one run a run
#: continues from -- a run's in its launch record (`run.json`'s
#: ``continued_from``), a point's start or the point it is continued from in
#: its `.continued-from` -- and a rung's gathered inputs, each from its run
#: (`.gathered-from`).
CONTINUED, GATHERED = "continued", "gathered"


@dataclass(frozen=True)
class HandOver:
    """WHAT ONE RUN TAKES FROM OTHER RUNS, AND THE RECORD THAT SAYS SO --
    every hand-over's one shape (`job-system.md` § 5.4), whoever decided it:
    the continuation door, the gather door, a launch again keeping what its
    last run was given, the points' walk.

    ``target`` is the run that takes -- a run, or a point of a run of
    points; ``files`` each file it takes, with the run it comes from;
    ``record`` which record says so: :data:`CONTINUED` -- the one run it
    continues from, ``source``: a run's said by its launch record, written
    at the send (`runrecord.write_launch`), a point's by its
    `.continued-from` -- or :data:`GATHERED`, each file with its run.
    ``walk``: copied by the walk just before the run starts (a point's
    start, which the point before it may finish in the same walk), not with
    the plan.  ``record_only``: no file copied, the record alone -- a run of
    points' own gather, what its points took in common, each point holding
    its own copies (`engines/transport.md` § 2a.11).  ``restage``: the
    names of the stage the files come from and of the run's own, where
    they differ -- each file named for the stage it now lies in
    (`runfiles.RunNames.restaged`)."""
    target: Path
    record: str
    files: Tuple[Tuple["runrecord.RunRef", str], ...] = ()
    source: Optional["runrecord.RunRef"] = None
    walk: bool = False
    record_only: bool = False
    restage: Optional[Tuple["runfiles.RunNames", "runfiles.RunNames"]] = None

    def __post_init__(self):
        if self.record not in (CONTINUED, GATHERED):
            raise ValueError(f"a hand-over's record is {CONTINUED!r} or "
                             f"{GATHERED!r}, not {self.record!r}")
        if (self.record == CONTINUED) != (self.source is not None):
            raise ValueError("a continued hand-over names the run it "
                             "continues from; a gathered one names a run "
                             "per file")

    @property
    def names_taken(self) -> List[str]:
        """The files it takes, by name, in order."""
        return [name for _src, name in self.files]

    def written_as_ended(self, base, label: str) -> Dict[str, str]:
        """THE FILES IT TAKES THAT WERE WRITTEN AS THEIR RUN ENDED
        (:func:`written_as_ended`, `running-a-job.md` § 3.6), each from the
        folder it is taken from, whose logs are ``label``'s."""
        out: Dict[str, str] = {}
        by_folder: Dict[Path, List[str]] = {}
        for src, name in self.files:
            by_folder.setdefault(Path(src.path(base)), []).append(name)
        for folder, names in by_folder.items():
            out.update(written_as_ended(folder, label, names))
        return out

def written_as_ended(folder, label: str, files) -> Dict[str, str]:
    """THE FILES WRITTEN AS THEIR RUN ENDED (`running-a-job.md` § 3.6):
    ``{name: why}`` for each of ``files`` in ``folder`` whose write time is
    at or after the second the run's monitor closed -- the monitor log's
    closing record (`parse/instruments/monitor.py`, ``ended_at``), read
    through the registry -- a file a scheduler's kill may have caught
    mid-write.  The log is ``label``'s run's in the folder.  Empty where no
    monitor closed, where every file was written before, and for a run that
    finished: its engine ended on its own, so a file from its last second is
    whole.  A fact shown, never a veto."""
    from datetime import datetime
    from .. import runfiles as _rf
    from ..parse import detect
    from ..runs import run_of, state_of
    folder = Path(folder)
    run = run_of(folder)
    if run is not None and state_of(run).state == "finished":
        return {}
    logs = _rf.find(folder, label, role=_rf.ROLE_MONITOR_LOG)
    if not logs:
        return {}
    log = logs[0][0]
    try:
        at = detect(str(log)).parse(log).metrics.get("ended_at")
        end_s = datetime.fromisoformat(at).timestamp() if at else None
    except Exception:                       # noqa: BLE001 -- an unreadable
        return {}                           # log says nothing
    if end_s is None:
        return {}
    out: Dict[str, str] = {}
    for name in files:
        try:
            wrote = (folder / name).stat().st_mtime
        except OSError:
            continue
        if wrote >= int(end_s):
            w = datetime.fromtimestamp(wrote).astimezone()
            out[name] = (f"written as the job ended ({w:%H:%M:%S}; the job "
                         f"ended {at[11:19]}), it may be incomplete; a start "
                         f"from it may need more iterations or fail; "
                         f"`--cold` starts without it")
    return out


def hand_over(base, h: HandOver, plan=None) -> List[str]:
    """CARRY ONE HAND-OVER OUT -- the one function every hand-over goes
    through (`job-system.md` § 5.4): its files copied into its run -- as
    real files, never linked, since the engine writes to those very names
    (`project-layout.md` § 1.6.5) -- unless the walk copies them
    (``h.walk``) or the record is all it is (``h.record_only``), and its
    record written beside the run: a point's start, or the point it is
    continued from, its `.continued-from` (`runrecord.write_continued_from`)
    -- a run's is its launch record's, written at the send -- and what it
    gathered, `.gathered-from` (`write_gathered_from`); each file named for
    the run's own stage where ``h.restage`` says so.  Into ``plan``
    (`jobset.planned.Plan`); with none, now.  Returns the files copied, by
    the names their source holds them under."""
    from .planned import Plan
    own = plan is None
    plan = Plan() if own else plan
    copied: List[str] = []
    if not (h.walk or h.record_only):
        for src, name in h.files:
            plan.copy(src.path(base) / name, Path(h.target) / (
                h.restage[1].restaged(name, h.restage[0]) if h.restage
                else name))
            copied.append(name)
    if h.record == CONTINUED:
        # ONE RECORD PER FACT (`job-system.md` § 5.4): a run's is its
        # launch record's; a point's, its own.
        if attempt_index(Path(h.target).name) is None:
            runrecord.write_continued_from(h.target, h.source, plan=plan)
    elif h.files:
        # A RECORD NAMES WHAT IT SAYS: a gather that took nothing writes
        # none (`runrecord.read_gathered_from`).
        runrecord.write_gathered_from(h.target, list(h.files), plan=plan)
    if own:
        plan.carry_out()
    return copied


def write_deck_line(deck, line: str, plan) -> None:
    """THE ONE LINE LAUNCH WRITES INTO A DECK (`architecture.md` § 2.2;
    `runs-of-points.md` § 3, op. 4): ``line`` -- a point's, where its kind
    says it goes on (`points.PointsOf.continues_at`) -- in place of the line
    of the run's copy ``deck`` that states the same keyword, its first word,
    as the deck's reader matches keywords (`parse.fdf.fdf_key`); read
    through ``plan`` (`jobset.planned.Plan`), which planned the copy, and
    written into it.  Prep's deck is unchanged."""
    from ..parse.fdf import fdf_key
    deck = Path(deck)
    key = line.split()[0]
    lines = plan.read_text(deck).splitlines(keepends=True)
    hits = [i for i, row in enumerate(lines)
            if [fdf_key(w) for w in row.split()[:1]] == [fdf_key(key)]]
    if len(hits) != 1:
        raise ValueError(f"{deck.name} states {key} {len(hits)} times: the "
                         f"line launch writes replaces one")
    lines[hits[0]] = line + "\n"
    plan.text(deck, "".join(lines))


def take_over(base, pdir, src, plan, *, restage=None,
              leave=()) -> List[str]:
    """A POINT DONE ELSEWHERE, TAKEN OVER into ``pdir`` -- THE ONE COPIER
    (`execution/runs-of-points.md` § 3, op. 3), for a warm, a carried and a
    reused take-over alike: the files of ``src``, the point that computed
    it or its copy, copied whole but what no copy carries
    (`warmfiles.never_carried`: an engine's scratch, a transient file), its
    folder's stamp -- ``pdir`` is this run's, opened as such -- a launch
    record (a rung run once is its own run's folder, whose `run.json` is
    that run's) and the records of where a folder came from
    (`.continued-from`, `.copied-from`): the run's index says where a point
    taken over came from (`taken_from`), the one record, and its folder
    holds none.  ``leave``: the files this
    run's gather gave the point, which stand -- a point taken over from a
    finished calculation, matched by what this gather gives it
    (`engines/transport-reuse.md`).  Each file named for the stage it now lies
    in where ``restage``, ``(the source's names, the run's)``, says so
    (`runfiles.RunNames.restaged`).  Into ``plan``; returns the files copied,
    by the names their source holds them under."""
    from ..warmfiles import never_carried
    records = {runfiles.CALCDIR_FILE, runfiles.LAUNCH_RECORD_FILE,
               runfiles.CONTINUED_FROM_FILE, runfiles.COPIED_FROM_FILE,
               *leave}
    copied: List[str] = []
    for f in sorted(Path(src).iterdir()):
        if not f.is_file() or f.name in records or never_carried(f.name):
            continue
        plan.copy(f, Path(pdir) / (restage[1].restaged(f.name, restage[0])
                                   if restage else f.name))
        copied.append(f.name)
    return copied


def gather_into(base, run, inputs, plan, *,
                record_only: bool = False) -> Optional[HandOver]:
    """A RUNG'S GATHER HANDED OVER into ``run``, a run or a point of one:
    ``inputs``, ``[(the run it comes from, filename)]`` -- what its kind's
    gather decided (the pair's ``gather`` part, `ready.gather_of`) -- copied
    with the record of what came from where (`.gathered-from`), into
    ``plan`` (:func:`hand_over`); ``record_only``, the record alone -- a run
    of points' own, its points holding the files.  The hand-over, or
    ``None`` for a run that takes nothing."""
    if not inputs:
        return None
    h = HandOver(Path(run), GATHERED, files=tuple(inputs),
                 record_only=record_only)
    hand_over(base, h, plan)
    return h


def prepare_attempt(calc, stage_name: str, *,
                    continue_from: Optional[str] = None,
                    cold: bool = False,
                    carry: Optional[List[str]] = None,
                    named: bool = True, plan=None,
                    state: Optional[str] = None,
                    detail: Optional[str] = None) -> "Attempt":
    """Set ONE stage up to run, and report what was done.

    ``plan`` receives the attempt's folder and everything put in it, and is
    read for the stage's files it already holds -- `prep` opens the attempt
    as part of its plan, written after the save (`job-system.md` § 5.0),
    and `launch` fills it as part of its own, written at the send; a caller
    with none has it written now.  ``calc`` is the calculation as the verb
    read it (A16): its plan -- the stage's row and the one it continues
    from.

    ``named`` says who chose ``continue_from``: the person, by ``--from``, or
    the launch, by default (`job-system.md` § 5.4) -- so a refusal quotes
    what was typed, never a ``--from`` nobody typed.  ``state`` and
    ``detail``, that run's state where the caller read it -- a launch
    again's (`submit._launch_again`) -- handed to the check
    (:func:`continuation_files`), so the state is asked once.

    The five steps § 1.6 names: **resolve** the next ``run-<n>``, **create**
    it, **copy** the deck / monitor / shared package in, **copy** whatever this
    run continues from, and **report** — the report being the point, since
    preparing is still design and the split from starting is what gives you
    somewhere to look before committing cluster time.

    ``continue_from`` is a bundle-relative attempt directory —
    ``"01_coarse/run-0"``. **Which run is never a guess** (§ 1.6):
    continuing from ``run-0`` and from ``run-2`` are different scientific
    choices, so the callers pass one they can name -- a first launch, by
    default, the stage before it's newest attempt, which must have
    finished, or the one a person named (`continuation.continuation_answer`,
    `job-system.md` § 5.4); a launch again, the SAME stage's latest
    (user, 2026-08-21).  ``cold=True`` means start
    clean, and with a directory per attempt that is simply *skip the copy* —
    there is nothing to move aside, because a fresh attempt is empty unless
    something is put in it.  A REUSED attempt -- never launched -- is
    emptied whole first (:func:`empty_run`), whoever fills it: prep
    preparing it again, or the launch that sends it.

    ``carry`` names the files to copy; it defaults to :func:`warm_carry` for
    **this pair** — the stage being prepared and the stage that produced the
    attempt named by ``continue_from``. They are **copied, never linked** — the
    engine writes to those very filenames, and writing through a link would
    destroy the result you started from.

    ``stage_name`` is the stage's name, as the verb resolved it at its entry.
    """
    jobset, base = calc.jobset, Path(calc.base)
    job = jobset.job(stage_name)

    # WHAT IT CONTINUES FROM, CHECKED BEFORE ANYTHING IS WRITTEN, so a
    # refusal leaves no attempt opened or stripped.
    names: List[str] = (
        continuation_files(calc, stage_name, continue_from,
                           named=named, carry=carry, state=state,
                           detail=detail)
        if continue_from and not cold else [])

    from .planned import Plan, bring
    own = plan is None
    plan = Plan() if own else plan
    stage_dir = job_folder(calc, job)
    plan.folder(stage_dir)
    attempt, is_new, stale = resolve_attempt(stage_dir, base=Path(calc.base))
    # A RUN A SAVED STATE HOLDS LAUNCHED is not filled again under its
    # number: the fresh one takes its place, and it is taken out whole.
    if stale is not None:
        empty_run(stale, plan)
        plan.remove_folder(stale)
    # AN ATTEMPT NEVER LAUNCHED, REUSED -- prepared again, or filled at the
    # launch after a refused send: what was put into it before is taken
    # out first, so it starts from what this one takes.  A changed mind
    # that left an `.XV` lying there would change nothing -- the engine
    # finds it and warm-starts anyway, the *"present but not honoured"*
    # failure wearing its other face, and silent.
    if not is_new:
        empty_run(attempt, plan)
    # THE ONE OPENER (`open_run`): the attempt and every container down to
    # it, each saying what it is -- container or run, which no name says:
    # whether a rung sweeps decides (`project-layout.md` § 1.4a).
    open_run(base, attempt, plan)
    # THE RUN'S SCRATCH FOLDER, opened with the run (`engines/transport.md`
    # § 2a.11): the rung declares it (`Job.scratch_dir`).
    if job.scratch_dir:
        open_scratch(base, calcdirs.RunPlace.of(attempt)
                     .scratch(job.scratch_dir), plan)

    brought = bring_files(calc, job, stage_dir, attempt, plan)
    bring(plan, [runfiles.PLUGINS_FILE], into=attempt, from_dir=stage_dir)

    # WHAT IT CONTINUES FROM, ONE HAND-OVER (`job-system.md` § 5.4): the
    # files the run holds of what the stage takes, and the record of the
    # run they came from, beside the run.
    hand = None
    if continue_from and not cold:
        source = runrecord.RunRef.read(continue_from)
        took = tuple((source, name) for name in names
                     if (source.path(base) / name).is_file())
        if took:
            hand = HandOver(attempt, CONTINUED, files=took, source=source)
            hand_over(base, hand, plan)
    if own:
        plan.carry_out()

    return Attempt(
        stage=stage_name,
        dir=attempt,
        fresh=is_new,
        brought=brought,
        hand=hand,
    )


def continuation_files(calc, stage_name: str, continue_from: str, *,
                       named: bool,
                       carry: Optional[List[str]] = None,
                       state: Optional[str] = None,
                       detail: Optional[str] = None) -> List[str]:
    """The files ``stage_name`` would carry from ``continue_from`` --
    CHECKED, never copied: that attempt exists, the stage declares warm
    files for this pair (:func:`warm_carry`), and the attempt holds at least
    one of them.  Raises ``ValueError`` otherwise, worded for who chose the
    run: the person, by ``--from`` (``named``), or the door that chose it --
    a first launch's default, or a launch again's own latest run
    (`job-system.md` § 5.4).  A run the door chose that holds none of them
    and is still going is refused naming it so, with the cold launch to
    type (R-L47), ``state`` and ``detail`` the caller's reading of it.

    ONE CHECK, asked by :func:`prepare_attempt` before it writes anything
    and by `launch` before it shows what it will send -- so a run named by
    ``--from``, or a first launch's, that cannot be continued is refused
    before the question, not after the yes -- and by
    `continuation.left_nothing`: a launch again's own latest run that
    holds none of them left nothing to go on from, and starts from the
    beginning, said alike by launch, `status` and prep's preview.
    ``calc`` is the calculation as the verb read it (A16): the stage's row
    and the one the run came from are both its plan's.
    """
    jobset, base = calc.jobset, Path(calc.base)
    said = (f"--from {continue_from!r}" if named else
            f"the run it continues from ({continue_from})")
    src = base / continue_from
    if not src.is_dir():
        raise ValueError(
            f"{said}: no such attempt under "
            f"{base}. Name an attempt directory that has already run, "
            f"e.g. '01_coarse/run-0'.")
    job = jobset.job(stage_name)
    # The pair, resolved here and nowhere else -- `--from` is what names
    # the source, so this is the first moment both stages are known.
    dir_of = job_dir_names(jobset)
    names = (carry if carry is not None
             else warm_carry(job, _source_job(jobset, dir_of, continue_from)))
    if not names:
        raise ValueError(
            f"{said}: {stage_name!r} declares no "
            f"warm-restart files, so there is nothing to continue.\n"
            f"  A stage whose description says `restart: clean` carries "
            f"no warm-restart file -- its deck reads none, so files copied "
            f"in would sit there unread.  A stage continues when its `restart` is "
            f"`continue` in {runfiles.TASK_FILE} at its prep; or start it "
            f"cold.")
    if not any((src / name).is_file() for name in names):
        if not named:
            from ..identity import TASK
            from ..parse.dirs.job import LIVE_STATES, status_words
            from .commands import block, launch_lines
            if state in LIVE_STATES:
                # STILL GOING (R-L47): it has left none of them yet.
                raise ValueError(
                    f"{said} is still going "
                    f"({status_words(state, detail)}) and holds none of "
                    f"the files this stage would continue from yet "
                    f"({', '.join(names)}).  Let it end and launch again, "
                    f"or launch it again cold, from the beginning:\n"
                    + block(launch_lines(TASK, stage_name, base=base,
                                         typed=(("--cold", True),))))
        raise ValueError(
            f"{said}: that attempt holds none "
            f"of the files this stage would continue from "
            f"({', '.join(names)}). Did it run?")
    return list(names)


def _source_job(jobset: JobSet, dir_of: Dict[str, str], continue_from):
    """Which job produced the attempt named by ``--from``, or ``None``.

    ``continue_from`` is bundle-relative and always ``<stage dir>/run-<n>``
    (`job-system.md` § 5.3), so the stage is the attempt's PARENT read back
    through the SAME naming authority that wrote it. Nothing is parsed out of
    the name: :func:`job_dir_names` is asked, and a parent that matches no job
    simply has no answer — which :func:`warm_carry` then treats as *unverified*
    rather than guessing.
    """
    parent = str(Path(continue_from).parent)
    for j in jobset.jobs:
        if dir_of.get(j.name) == parent:
            return j
    return None


@dataclass(frozen=True)
class Consolidated:
    """ONE RUN'S ANSWER TO `consolidate` (:func:`consolidate`): its stage,
    its run's folder (``None`` for a stage with no run yet); the write's
    failure in its plugin's words (``failed``); each of its files that did
    not read, said (``unread``: `run_plugins.trouble_said`), its result
    written without them; the job that kept the verb
    from it, said (``kept``); and, for a run the verb named, its
    `continuation.RunResult` as it is shown after, which the stage's line is
    composed from (`runstatus.stage_line`)."""
    stage: str
    run: Optional[Path]
    failed: Optional[str] = None
    unread: Tuple[str, ...] = ()
    kept: Optional[str] = None
    got: object = None


def consolidate(calc, stage: Optional[str] = None, *, force: bool = False,
                filled: Optional[List[Path]] = None
                ) -> Tuple[Consolidated, ...]:
    """A RUN'S RESULT AND SUMMARY BROUGHT IN LINE WITH ITS OWN FILES, by its
    plugins (`execution/monitor-plugins.md` § 2, § 6;
    `execution/job-system.md` § 5.3) -- the one entry for its callers,
    ``calc`` the calculation as the verb opened it (A16); one answer per
    run.  **For a person** -- `jobset consolidate` and the Results tab's
    *Rebuild* -- ``stage``'s newest run, or with no stage every stage's in
    turn: the event ``asked``, each handed its run's calls, read from their
    own files.  A run whose lock names a job still going, or one this machine
    cannot ask about, is left as it is and the job named, unless ``force``;
    a pending run, or a stage with no run, is left too; one that does not
    read is its answer's ``failed``, in its reader's words.  **For launch** --
    ``filled``, the runs it filled, once its plan is carried out
    (`execution/job-system.md` § 6.0, step 4) -- the event ``filled``.  A
    plugin's failure is its answer's ``failed``, never raised."""
    from .. import run_plugins
    from ..joblist import going_of
    from ..kind_table import plugins_of
    from ..parse.dirs.job import LIVE_STATES
    from ..runs import openable
    entries = plugins_of(str(calc.task.calculation), str(calc.task.engine))

    def rebuilt(run: Path, event: str, handed=None) -> dict:
        try:
            done = run_plugins.raise_event(run, event, entries=entries,
                                           handed=handed)
        except (OSError, ValueError) as exc:
            return {"failed": str(exc)}
        said = [o.words for o in done if not o.ok]
        unread = tuple(run_plugins.trouble_said(t) for o in done
                       if o.ok for t in o.troubles)
        if not said and unread and openable(run)[0] is None:
            # NO RESULT, AND A FILE IT IS WRITTEN FROM NOT READ.
            said, unread = list(unread), ()
        return {"failed": "; ".join(said) or None, "unread": unread}

    if filled is not None:
        from ..calcdirs import where
        from ..identity import stage_name
        return tuple(Consolidated(
            stage=str(stage_name(where(Path(run)).stage)), run=Path(run),
            **rebuilt(Path(run), run_plugins.FILLED))
            for run in filled)
    from .continuation import stage_result, stage_shown
    answers = []
    for name in ([stage] if stage is not None
                 else [s.name for s in calc.task.stages]):
        got = stage_result(calc, name)
        if got.run is None or got.state in ("pending", "unreadable"):
            answers.append(Consolidated(
                name, got.run, got=got,
                failed=got.detail if got.state == "unreadable" else None))
            continue
        run = Path(got.run)
        keeps = None if force else run_plugins.keeper(run)
        if keeps is not None:
            going, job, _said = going_of(calc.base, run)
            if job is None and got.state in LIVE_STATES:
                # LAUNCHED FROM ANOTHER MACHINE, and its folder reads live:
                # no job here to ask.
                going = None
            if going is not False:
                answers.append(Consolidated(name, run, got=got,
                                            kept=_kept_said(
                                                calc, name, keeps, going, job)))
                continue
        made = rebuilt(run, run_plugins.ASKED, None if got.reading is None
                       else {"rows": got.reading.rows})
        answers.append(Consolidated(name, run, **made,
                                    got=stage_shown(calc, name)))
    return tuple(answers)


def _kept_said(calc, stage: str, keeps, going, job) -> str:
    """THE JOB THAT KEEPS A RUN'S SUMMARY, said to a person who asked for it
    rebuilt (`execution/monitor-plugins.md` § 6), by the id `molbuilder jobs`
    lists it under (``job``), or the lock's own where this machine holds
    none: that it is still ``going``,
    or cannot be asked about from here, and the line that rebuilds all the
    same."""
    from .commands import command
    return (f"job {job.id if job is not None else keeps['job']} on {keeps['machine']} "
            + ("is still going" if going else
               "cannot be asked about from this machine")
            + " and keeps this run's result itself -- to rebuild it all the "
              "same: " + command("consolidate", base=calc.base,
                                 flags=("--stage", stage, "--force")))


__all__ = [
    "Consolidated", "consolidate",
    "Attempt", "CONTINUED", "GATHERED", "HandOver", "hand_over",
    "write_deck_line", "gather_into", "take_over",
    "bench_owner", "bench_stage_of", "scratch_in", "ScratchFile",
    "materialize", "latest_attempt", "newest_launched", "runs_launched",
    "job_folder", "launched_run",
    "resolve_attempt", "ever_launched", "empty_run",
    "empty_old_points", "prepare_attempt", "open_sweep_run",
    "open_run",
]
