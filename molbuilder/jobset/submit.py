"""The launch door's engine -- the one entry `launch` runs: its plan, shown
and asked by the verb, then sent as it was shown (`docs/execution/
job-system.md` § 6.0; § 5.3, § 7; the run script's contract is
`job-contracts.md` § 2.6).

``prep`` derives the work and lays out the tree; THIS module sends it, in the
order § 6.0 states:

1. **the plan** (:func:`plan_launch`), nothing written -- the work
   (:func:`_the_group`) and its SUBMISSIONS, each one scheduler job or one
   process here walking one or more MEMBERS, each planned by the one member
   planner (:func:`_plan_member`; a benchmark's trial, :func:`_plan_trial`):
   the run it runs in, what it takes and how that run ended; the gates; the
   queue; the exact line and every script the send will write.  The
   submission builders, one plan (:class:`LaunchPlan`) each:

   * **one job** (:func:`_plan_stage`) -- a stage, or a benchmark's named
     trial; a stage whose run is a run of points sent as the points' walk
     (:func:`_points_walk`).  A stage launched before is launched again,
     however it ended -- warm, from its own latest run, or cold (user,
     2026-10-07: "run continue warm or cold is user's decision, and error or
     not, that's user's responsibility");
   * **a group's job** (:func:`_plan_group`) -- its members walked in the
     ladder's order, under the header its prep wrote;
   * **a benchmark's walk** -- ONE job per resource shelf of a sweep sent
     to a queue, or its unlaunched trials run here, the trials in sequence
     (`generator.md` § 4.3a, `_walk_script`);

2. **shown** (:meth:`LaunchPlan.shown`) and 3. **asked**, by the verb --
   ``ask`` mode asks the scheduler about each submission instead
   (:func:`ask_launch`: its kind's ask on the same line), and a dry
   run stops there; neither writes anything.  What a launch shows and says
   lives here, for the verb and the Jobs tab alike -- the plan as shown
   (:func:`launch_shown`, :func:`launch_footer`) and what was sent
   (:func:`launch_results`) -- the Jobs tab's Send an answer to the same
   question as the verb's (`job-system.md` § 6.0, *From the Jobs tab*);
4. **the send** (:func:`send_launch`), deciding nothing: the folder checked
   against the one the plan was made from, the plan's writes carried out,
   each submission out through ONE function (:func:`_go`), each member's
   ``run.json`` written by the one writer;
5. **the record** -- each submission handed to the verb's ledger the moment
   it goes.

Every door builds its scheduler line through ONE request
(:func:`_sbatch_request`): the header its prep wrote, sent as it is, and the
one value a launch may restate, a submitted job's wall.  The scheduler is
handed one job per invocation -- a grouped bench one per shelf.
"""

from __future__ import annotations

from ..persist import acting as _acting  # an acting verb (`job-contracts.md` § 6.1b)

import dataclasses
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Dict, List, Optional,
                    Sequence, Tuple)

if TYPE_CHECKING:
    from ..scheduler.record import Environment

# The record's one spelling for a wall, written in ONE place.  A second
# formatter here would be a second answer to "what does a walltime look
# like on disk?".
from ..scheduler.quantities import slurm_time as _slurm_time

from .agreement import TrialNotCold, check_trial_starts_cold
from .model import KIND_LADDER, KIND_SWEEP, Job, JobSet, Resources
from .continuation import (Continuation, ended_with_nothing, relaunch,
                           warm_left)
from .commands import left_nothing_said
from .ledger import rel_to
from .planned import Plan, found, named_by
from ..identity import (BENCH, JOBS_PROG, TASK, checkpoint_as_typed,
                        in_double_quotes, jobs_as_typed)
from ..runfiles import (GROUP_HEADER, GROUP_LOG, GROUP_RUN_SCRIPT,
                        NEXT_POINT_FILE, ROLE_FINISH_SCRIPT, ROLE_PICK_SCRIPT,
                        ROLE_PLAN_SCRIPT, ROLE_RUN_SCRIPT,
                        ROLE_SESSION_LOG,
                        GroupNames,
                        RunNames)
from .materialize import (CONTINUED, GATHERED, HandOver, ever_launched,
                          gather_into, hand_over, job_folder, latest_attempt,
                          newest_launched)
from .naming import job_dir_names, open_container, run_names
from ..runpoints import FAILED, NOT_RUN
from ..runrecord import TAKEN_OVER, LaunchRecordError, RunRef, took_over_said
from ..scheduler.kinds import (CPUS_PER_TASK, JOB_ID, LAUNCH_CLAIM,
                               LAUNCH_CLAIM_VAR, NTASKS)
from .commands import block, command as _cmd, launch_lines, rollback


class SubmitError(Exception):
    """A JobSet could not be launched -- a mode, a member or a prepared
    file it lacks, or the scheduler's refusal -- in the sentence a person
    reads."""


#: The codes a :class:`JobResult` can carry -- a CLOSED set, enforced on
#: construction, so a reader matches a code and never a sentence's words.
JOB_RESULTS: Tuple[str, ...] = (
    "submitted", "ran", "failed", "unread", "started", "planned", "asked",
    "not asked", "scheduler refused", "stays pending", "rides", "already run",
    "skipped", "takes", "unwritten")


@dataclass
class JobResult:
    """What happened to one job.  ``command`` is the exact line that ran or
    would run -- empty on a line that only reports.  In ``submit`` mode
    ``job_id`` is the scheduler's id; in ``direct`` mode ``returncode`` is the
    process exit status.  ``status`` is one of :data:`JOB_RESULTS` -- a
    code, which every reader matches -- and ``said`` the sentence shown
    beside it, when there is one:

    * ``submitted`` / ``ran`` -- it went; ``ran``, here and waited on, its
      process ended; ``failed`` -- it ran here and a member did not finish,
      by the status door (the launch verb's reading, ``detail`` its words);
      ``unread`` -- it ran here, and how it ended could not be read
      (``detail``: why);
      ``started`` -- it went here, in the background;
    * ``planned`` (dry-run) / ``asked`` (``--mode ask``: nothing was sent,
      and ``prediction`` carries what the scheduler said; ``command`` is the
      line that would be SENT) / ``not asked`` (past the query cap);
    * ``scheduler refused`` (this shelf was rejected; the rest still went) /
      ``stays pending`` (its shelf was refused, so it was never sent);
    * ``rides`` -- a stage of a group, a benchmark's trial or a run's point,
      launched by its group's, its shelf's or its sweep's one job (``said``:
      which);
    * ``already run`` (ask) / ``skipped`` (direct) -- a trial measured
      before, passed over by name;
    * ``takes`` -- a member, and what it takes (``said``: ``WOULD launch it
      ...`` when planned or asked, ``launched ...`` when sent);
    * ``unwritten`` -- a run it filled whose result or summary its plugins
      could not write (``detail``: their words; ``said``: its way on) -- said, and the send goes on
      (`job-system.md` § 6.0, step 4)."""
    name:       str
    command:    List[str]
    status:     str
    job_id:     Optional[str] = None
    returncode: Optional[int] = None
    #: What is known about this shelf's fate.  After a ``scheduler refused``,
    #: the scheduler's own words -- carried rather than raised, because ONE
    #: refused shelf must not cancel the shelves behind it, so the failure
    #: travels back as data (2026-08-30).
    detail:     Optional[str] = None
    #: Only in ``ask`` mode.  ``None`` everywhere else, and a ``Prediction``
    #: whose ``start`` is ``None`` when the scheduler declined to predict -- which
    #: is reported as *unknown*, never as *soon*.
    prediction: Optional[object] = None
    #: WHICH QUEUE prep placed it on, by name (2026-08-30): where several
    #: queues share one partition, ``-p htc`` reads as *htc* to anyone
    #: scanning it -- Sol's `debug` is (htc, debug) and its `htc` is (htc,
    #: public).  The name is the fact; the header's lines its rendering.
    domain:     Optional[str] = None
    #: THE REQUEST THE LINE SENDS, as the header its prep wrote carries it
    #: -- its directive lines, read back by the header's reader
    #: (`Kind.directive_lines_of`), the wall the line restates in its place:
    #: what the question and a dry run show (`submission.md` S4).  ``()``
    #: for a run here.
    request:    Tuple[str, ...] = ()
    #: The sentence shown beside the status, when it has one -- what a
    #: member takes, what a member rides, how a trial was passed over.
    said:       Optional[str] = None
    #: ITS ADDRESS ON THE JOBS LIST (`joblist.Job`), where one was kept --
    #: the job a page names after its Send (`job-system.md` § 6.0, *From
    #: the Jobs tab*).  A run here waited on's is removed by the launch verb
    #: once it has said how the run ended -- so the status door it reads by
    #: still asks the process (`job-system.md` § 6.0a).
    address:    Optional[object] = None

    def __post_init__(self) -> None:
        if self.status not in JOB_RESULTS:
            raise ValueError(f"JobResult.status must be one of "
                             f"{JOB_RESULTS}; got {self.status!r}")

    @property
    def shown(self) -> str:
        """The result as a person reads it: its sentence, else its code."""
        return self.said or self.status


@dataclass(frozen=True)
class _Placed:
    """Where prep placed the work -- the queue its jobs record
    (`job-set.json`'s ``placement``, `job-system.md` § 6.0): its name, and
    the partition and qos prep bound it to on the target's record."""
    name: str
    partition: str
    qos: str


def _placed_by_prep(jobs) -> "Optional[_Placed]":
    """The one queue the work's prep recorded -- its members' placement,
    which a group and a benchmark share by construction (prep refuses a group
    whose members name two, `group.envelope`; a benchmark measures on one,
    `prep_inputs.bench_inputs`) -- or ``None`` where it placed none: a
    machine with no queues, a prep that wrote no header.  Launch reads it and
    decides nothing (`scheduler.md` R9)."""
    p = jobs[0].placement or {}
    return (_Placed(p["domain"], p["partition"], p["qos"])
            if p.get("domain") else None)


@dataclass(frozen=True)
class _Sent:
    """THE REQUEST A LINE SENDS, read off what is sent (`job-system.md`
    § 6.0: launch places nothing again) -- a queue's: the header its prep
    wrote, its wall and memory as the header carries them
    (`kinds.Kind.directive_value`), the wall the launch's ``--time`` when it
    restates it (``restated``); a run here's: the wall its own card states
    (`running-a-job.md` § 3.6).  What ``run.json``'s ``placed_on`` records
    beside the queue and the job is told (``MB_WALL_S``)."""
    time: Optional[str] = None
    mem: Optional[str] = None
    #: The wall is the launch's ``--time``, restated on the line.
    restated: bool = False


def _wall_s(r: Resources) -> Optional[int]:
    """The wall a run's own card states, in seconds -- what a run here is
    told (`running-a-job.md` § 3.6) -- or ``None``: it runs until done."""
    from ..scheduler.quantities import parse_walltime
    return parse_walltime(r.time) if r.time else None


def _counts_of(r: Resources) -> List[str]:
    """What every ``.run.sh`` is started with: its job's counts, as its line
    passes them -- ``-np N``, ``-omp M``, the ones stated (the run script's
    arguments, `runwrap._args_parse`).  Nothing else: a run is one start, and the run script
    takes no number of its own (`project-layout.md` § 1.6.1)."""
    return ((["-np", str(r.mpi_np)] if r.mpi_np else [])
            + (["-omp", str(r.cpus_per_task)] if r.cpus_per_task else []))


# --------------------------------------------------------------------- #
#  the two execution paths                                              #
# --------------------------------------------------------------------- #

def _machine_of(base) -> "Environment":
    """THE MACHINE THE CALCULATION IS SET TO -- its own copy of that
    machine's record, prep's file and no other (`configuration.md` M-3;
    `scheduler.md` R9), read through its door
    (`record.calculation_environment`), whose scheduler kind spells the line
    (§ 6a).  Read to spell, never to decide: what is sent is prep's."""
    from ..scheduler.record import UnknownTarget, calculation_environment
    try:
        rec = calculation_environment(base)
    except UnknownTarget as exc:
        raise SubmitError(str(exc)) from None
    if rec is None:
        raise SubmitError(
            f"{base} holds no record of its machine -- a calculation is "
            f"launched after its prep, which copies it")
    return rec


def _job_id_of(kind, answer: str) -> str:
    """The id the scheduler answered a send with (its kind's ``job_id``)."""
    jid = kind.job_id_of(answer)
    if jid is None:
        raise SubmitError(f"could not read the job's id from {kind.what}'s "
                          f"answer: {answer!r}")
    return jid


def _own_walls(mode: str, inside: Optional["Inside"]) -> bool:
    """Whether each run is told its own card's wall (`running-a-job.md`
    § 3.6): a run here, or a walk here -- unless it rides a sequence's job
    sent to a queue, whose every run counts the job's wall from the job's
    start, handed down unchanged."""
    return mode == "direct" and not (inside is not None
                                     and inside.in_a_queue_job)


def _needs_header(mode: str, machine) -> bool:
    """Whether a submission's header must be there: it is sent
    (``submit``), or asked about where the machine has a scheduler to ask
    -- its record's kind, never this computer's PATH (`scheduler.md`
    § 6a)."""
    return mode == "submit" or machine.kind.queue


def _scheduler_job_name(jobset: JobSet, name: str) -> str:
    """What the scheduler lists: the calculation, then the job within it --
    ``bdt_au/coarse``, a benchmark shelf's ``bdt_au/bench-group-cpu-G0N4C1``
    (`job-contracts.md` § 6.3).

    The id first, because that is the thing you are trying to tell apart
    when several calculations are queued at once, and the job second
    because within one calculation that is the question.  EVERY door names
    its job here.
    """
    return f"{jobset.name}/{name}"


#: How many questions to the scheduler one `--mode ask` will make.
#:
#: Politeness, not a rule about queues: asking enqueues nothing, so the
#: one-at-a-time submission rule does not reach it.  A benchmark grid is
#: the case that matters and is usually a handful of shelves; past this the
#: rest are named as unasked rather than silently dropped.
ASK_MAX_QUERIES = 24

def _no_sbatch(what: str, name: str, *, base, told, machine,
               redo: Optional[str] = None) -> str:
    """The one answer to *there is no scheduler header*, whichever door
    finds it missing (`scheduler.md` § 6a, *When there is no header*):
    prep withholds the ``.sbatch`` where the machine it prepared for names
    no queue, or where
    it was told to (``prep --no-sbatch``) -- each said with its own way
    back.  A machine with a queue is another machine, and a
    calculation is set to the machine of its first prep (`configuration.md`
    M-3): the way there is the state saved before that prep.

    THE RUN HERE AS A COMMAND -- the launch ``told`` names, with its flags
    as typed that a run here reads (`commands.launch_with`).  ``redo`` is
    how the work is prepared again (`_redo`; a benchmark's, the state saved
    before its prep).  ``machine`` is the calculation's copy of its
    machine's record (:func:`_machine_of`)."""
    from .commands import block, launch_with
    here = block([launch_with(told["kind"], told["stage"], told["trial"],
                              base=base, mode="direct",
                              typed=told["flags"],
                              groups=(told["group"]
                                      if isinstance(told.get("group"), list)
                                      else [told["group"]]
                                      if told.get("group") is not None
                                      else ()))])
    if machine.kind.queue:
        # THE MACHINE NAMES A QUEUE, so prep was told to write no header
        # (`prep --no-sbatch`, `scheduler.md` § 6a's second case).
        return (f"{what}: there is no scheduler header ({name}) -- it was "
                f"prepared with --no-sbatch.  To run it here:\n{here}\n"
                f"  To send it to a queue, prepare it again without "
                f"--no-sbatch: "
                + (redo or rollback("the benchmark's prep", base=base)))
    return (f"{what}: there is no scheduler header ({name}) -- the "
            f"machine it was prepared for names no queue (its record's scheduler has none).  To run it here:\n"
            f"{here}\n  For a machine with a queue, prep it for that "
            f"machine (--target, its record's name) -- a calculation is "
            f"set to the machine of its first prep, so "
            + rollback("its first prep", base=base))


def _sbatch_request(*, header: Path, placement: "Optional[_Placed]",
                    time_s: Optional[int], job_name: str, script: str,
                    run_args: Sequence[str], machine
                    ) -> Tuple[Optional[_Sent], object, List[str],
                               Optional[str]]:
    """THE ONE LINE, for every door that hands work to the scheduler -- a
    stage, a group, a grouped bench's shelf, a run of points
    (`scheduler.md` § 6a): the header prep wrote -- for a walk, the one
    written from the queue prep recorded and its members' requests -- sent
    as it is.  **Launch decides nothing** (`job-system.md` § 6.0;
    `scheduler.md` R9): the line names the job, carries what the launch
    restates (`commands.LAUNCH_FLAGS` -- a submitted job's wall,
    ``time_s``), the launch claim and the run's arguments, in the words of
    the scheduler kind of ``machine`` -- the calculation's copy of its
    machine's record -- from where its commands are there
    (`kinds.Kind.line`, `scheduler.md` § 6a).

    Returns ``(sent, placement, command, outputs_in)``: the request as
    sent, read off ``header`` -- the one prep wrote, where it lies -- its
    wall the one restated (:class:`_Sent`), which ``run.json`` records beside
    the queue (:func:`_placed_on`); the placement prep recorded; the exact
    line; and the folder, from where the line runs, the scheduler writes the
    job's own output files in: the header's own, as it asks
    (`runwrap.render_sbatch`'s ``where``) -- ``None``, and no line, with no
    queue.

    ``run_args`` are the run script's arguments (:func:`_counts_of`:
    ``-np``, ``-omp``), set after the ``.sbatch`` name, which forwards
    them (``bash <base>.run.sh "$@"``).  A submission whose script walks
    several members hands each member its own inside that script, and passes
    none here.
    """
    from .commands import launch_flag
    kind = machine.kind
    # A MACHINE WITH NO QUEUE HAS NO LINE: asked about, it answers that
    # there is no scheduler (:func:`_ask`); sent, its missing header is
    # refused first (:func:`_needs_header`).
    if not kind.queue:
        return None, placement, [], None
    lines = kind.directive_lines_of(header.read_text(errors="replace"))
    row = launch_flag("--time")
    sent = _Sent(time=(_slurm_time(time_s) if time_s is not None
                       else kind.directive_value("wall", lines)),
                 mem=kind.directive_value("memory", lines),
                 restated=time_s is not None)
    if sent.time is None:
        # A HEADER THAT STATES NO WALL is not one prep wrote: prep states
        # every job's wall or refuses (R-P13).  Refused here, the header
        # named (R-L44).
        raise SubmitError(
            f"{header} states no time limit ({kind.name}'s `wall` directive), so "
            f"the launch cannot say what it sends -- prep writes one into "
            f"every header, so this one was edited since.  Prepare it again "
            f"where nothing of it was launched, or restore the state saved "
            f"before it was edited (`{checkpoint_as_typed()[0]}`); --time "
            f"states the time limit for this launch alone.")
    restated = (kind.restated(row.says, sent.time) if sent.restated
                else [])
    # The launch-door claim, EXPLICIT on the line: environment inheritance
    # alone is fragile (a site may not pass a plain variable on), and the
    # line wins over site defaults, so the claim reaches the job wherever it
    # runs (job-contracts.md § 2.6).
    # THE WALL IT IS SENT WITH, told to the job (`running-a-job.md`
    # § 3.6): the one restated, else the header's -- the value `run.json`
    # records as `placed_on.time` -- in seconds.
    from ..scheduler.quantities import parse_walltime
    cmd = kind.line(machine.scheduler.commands(), job=job_name,
                    restated=restated,
                    header=script, args=run_args,
                    wall_s=parse_walltime(sent.time))
    return sent, placement, cmd, os.path.dirname(script)


def _ask(name: str, cmd: List[str], cwd: Path, *, kind,
         domain: Optional[str] = None) -> JobResult:
    """The line that WOULD be sent, asked about -- its kind's ``ask`` after
    the command (`kinds.Kind.asking`): the scheduler answers instead of
    enqueueing.  Writes and records nothing.

    The result carries the line that would be SENT; the ask goes in only
    in what is run, so it cannot be shadowed and is never shown as the line
    to send.  The header asked about is the one the line sends, its prep's.
    No scheduler is an answer, not an error: on a machine whose record's
    kind has no queue there is nothing to queue behind.
    """
    from .ask import Prediction, answer_of
    if not kind.queue:
        return JobResult(name, cmd, "asked", domain=domain,
                         prediction=Prediction(no_scheduler=True,
                                               refused="no scheduler here"))
    try:
        cp = subprocess.run(kind.asking(cmd), cwd=str(cwd),
                            capture_output=True, text=True)
    except OSError as exc:
        # "I could not reach the scheduler" is what the person asked about.
        return JobResult(name, cmd, "asked", domain=domain,
                         prediction=Prediction(
                             refused=f"could not run {cmd[0]!r}: {exc}"))
    # A non-zero return is an answer too -- "this queue cannot take it" is
    # often the one worth reading.
    return JobResult(name, cmd, "asked", domain=domain,
                     prediction=answer_of(kind, (cp.stdout or "")
                                          + (cp.stderr or "")))


def _as_found(path, base) -> str:
    """A file the plan reads where it lies, as it is now (`planned.found`)."""
    return f"{rel_to(base, path)}: {found(path)}"


def _gathered_from(took: List[dict]) -> str:
    """What a gather takes, each file by the run it comes from --
    ``T.DM from 01_seed/run-0; T.TS.HSX from 04_device/run-1`` -- a point's
    file said by its run (`RunRef.run_folder`), its points the walk's to say
    (`job-system.md` § 6.0, step 1: what each member takes, shown)."""
    from ..runrecord import gathered_said
    by: Dict[str, List[str]] = {}
    for t in took:
        files = by.setdefault(t["from"].run_folder(), [])
        if t["file"] not in files:
            files.append(t["file"])
    return "; ".join(gathered_said(", ".join(fs), run)
                     for run, fs in by.items())


@dataclass
class _Member:
    """One prepared run a submission runs, decided BEFORE anything is
    written (`job-system.md` § 6.0, step 1) -- a stage's run is one member,
    a run of points too (its walk sends the points), and a benchmark's
    shelf its pending trials: where it runs, where its deck and wrappers
    are read from now, and what it follows."""
    job: Job
    #: The job's own folder: the stage's, or the trial's.
    container: Path
    #: Where it runs: its run -- launched again, the one the send opens.
    run_dir: Path
    #: Where its deck and wrappers are read before it is sent -- the files
    #: its run runs from: the stage's own folder its run is filled from
    #: (`materialize.prepare_attempt`); a run of points, its first walked
    #: point's; a benchmark's trial, its run.
    read_from: Path
    #: The names of its stage's files (`naming.run_names`).
    names: "RunNames"
    #: What the results and the ledger call it when the job's name does not
    #: -- a point's ``<stage>@<point>``.
    label: Optional[str] = None
    #: It is a stage launched before, launched again (`job-system.md` § 5.4).
    again: bool = False
    #: Its stage's FIRST launch, taking what it builds on (`job-system.md`
    #: § 6.0, step 1).
    first: bool = False
    #: Cold: it takes nothing from a run -- launched again, nothing of its
    #: own; at a first launch, nothing of the stage before it.
    cold: bool = False
    #: What it continues from -- at a first launch, what it builds on (the
    #: stage before it); launched again warm, its own latest run, or a run
    #: named by ``--from`` -- one `Continuation` from the one door, or
    #: ``None``.
    continuation: Optional[Continuation] = None
    #: WHAT ITS RUN TAKES FROM OTHER RUNS, each one hand-over
    #: (`materialize.HandOver`, `job-system.md` § 5.4): the run it continues
    #: from and what it copies -- a stage's restart files; a run of points
    #: continuing from the run its points are taken over from -- and a
    #: rung's inputs, where its kind gathers them: gathered at its first
    #: launch, anew with ``--gather``, or launched again those its last run
    #: was given.  A point's own
    #: hand-overs are its walk's (:func:`_points_walk`).
    hands: Tuple[HandOver, ...] = ()
    #: The gather as the ledger records it: each file, the run it came
    #: from, the point it was gathered at -- a gather made at this launch.
    took: List[dict] = field(default_factory=list)
    #: A RUN OF POINTS: each point's folder in its run and the point, as
    #: the opener opened them (`materialize.open_sweep_run`) -- the walk
    #: sends them (:func:`_points_walk`) -- or ``None`` for a run of one.
    points: Optional[list] = None
    #: Launched again: the stage's newest launched run, which it continues
    #: (`materialize.newest_launched`) -- ``None`` at a first launch.
    ran: Optional[Path] = None
    #: A run of points' walk, said whole (:func:`_points_walk`): which
    #: points it takes over from the newest launched run and which it runs,
    #: each from what start -- ``None`` for a run of one.
    walk: Optional[str] = None
    #: The calculation's folder, so what the plan says names it.
    base: Optional[Path] = None
    #: Launched again warm: its newest launched run, named from the
    #: calculation, where that run left nothing to go on from -- a run of
    #: one as launch opens it, a run of points as its walk finds it; it
    #: starts from the beginning, said in the one sentence
    #: (`job-system.md` § 5.4).
    left_nothing_in: Optional[str] = None

    @property
    def name(self) -> str:
        return self.label or self.job.name

    @property
    def continued(self) -> Optional[HandOver]:
        """Its run's continued hand-over -- the run it continues from --
        or ``None``."""
        return next((h for h in self.hands if h.record == CONTINUED), None)

    @property
    def carries(self) -> List[str]:
        """The restart files it copies from the run it continues from."""
        h = self.continued
        return h.names_taken if h is not None else []

    @property
    def warned(self) -> Dict[str, str]:
        """The files it takes that were written as their run ended
        (`running-a-job.md` § 3.6): a hand-over's, from the folders it
        copies from."""
        h = self.continued
        return (h.written_as_ended(self.base, self.names.label)
                if h is not None and h.files else {})

    @property
    def gathered(self) -> List[str]:
        """A rung's gathered inputs, copied with their record."""
        return [n for h in self.hands if h.record == GATHERED
                for n in h.names_taken]

    @property
    def carried_gather(self) -> List[dict]:
        """Launched again, the inputs its run was given, each with the run
        it came from (its `.gathered-from`) -- ``[{file, from}]``, as a
        first launch's gather (:attr:`took`) is said."""
        return [{"file": n, "from": src} for h in self.hands
                if h.record == GATHERED for src, n in h.files]

    @property
    def follows(self) -> bool:
        """It takes from a run, or says it takes nothing -- a stage launched
        again, or a stage's first launch."""
        return self.again or self.first

    def _where(self) -> str:
        """Where it runs: its attempt."""
        return f"into {self.run_dir.name}"

    def said(self) -> str:
        """The member as the plan holds it, in one line: where it runs, what
        it follows, how that run ended and what is copied from it."""
        line = f"{self.name}: runs in {rel_to(self.base, self.run_dir)}"
        if self.walk is not None:
            line += "; " + self.walk_said
        elif self.again:
            line += "; " + self._says(would=True)
        return line

    @property
    def _left_said(self) -> str:
        """Where its newest run LEFT NOTHING TO GO ON FROM, that run's one
        sentence, said first (`job-system.md` § 5.4); else nothing."""
        return (f"{left_nothing_said(self.left_nothing_in)}; "
                if self.left_nothing_in is not None else "")

    @property
    def walk_said(self) -> Optional[str]:
        """A run of points' walk as the plan's line and the ledger hold it,
        after :attr:`_left_said`."""
        if self.walk is None:
            return None
        return self._left_said + self.walk

    def _says(self, *, would: bool) -> str:
        """What it follows, after where it runs: *it* and what it takes
        (:meth:`_takes`) -- a launch again whose newest run LEFT NOTHING TO
        GO ON FROM, that run's one sentence first (`job-system.md` § 5.4),
        then a run of points' walk."""
        if self.left_nothing_in is None:
            return "it " + self._takes(would=would)
        if self.walk is not None:
            return f"{self._left_said}it {self.walk}"
        return self._takes(would=would)

    def _takes(self, *, would: bool) -> str:
        """What it takes, warm or cold."""
        if self.continuation is not None:
            # WHAT IT CARRIES FROM ITS OWN RUN, then the inputs its kind
            # gathered, each from the run it came from (`job-system.md`
            # § 5.4) -- never said as copied from the run it continues.
            carried = self.carried_gather
            return (self.continuation.line(list(self.carries), would=would,
                                           warned=self.warned)
                    + (f"; {'would take' if would else 'took'} the inputs "
                       f"its kind gathered: " + _gathered_from(carried)
                       if carried else "")
                    + (f"; {self.walk}" if self.walk is not None else ""))
        # A SWEEP'S WALK SAYS WHICH POINTS RUN AND FROM WHAT -- what its
        # first launch gathers, or warm or cold what it takes over
        # (`engines/transport.md` § 2a.11: "Launch shows which points it
        # takes over and which it runs"); cold, it is every point.
        if self.walk is not None:
            return self.walk
        start = "would start" if would else "starts"
        if self.first:
            if self.took:
                return (f"{'would gather' if would else 'gathered'} "
                        + _gathered_from(self.took))
            return (f"{start} from its deck"
                    + (" -- cold, " if self.cold else ", ")
                    + "nothing taken from another run")
        gathered = (f", with the inputs its kind gathered "
                    f"({', '.join(self.gathered)})" if self.gathered else "")
        if self.left_nothing_in is not None:
            return left_nothing_said(self.left_nothing_in) + gathered
        if self.cold:
            return (f"{start} cold -- from its deck alone, nothing taken "
                    f"from a run of its own{gathered}")
        return (f"{start} over -- nothing is handed on from a run of its "
                f"own{gathered}")

    def would(self) -> str:
        """What it follows, said before anything is sent."""
        return (f"WOULD launch it{' again' if self.again else ''} "
                f"{self._where()}: " + self._says(would=True))

    def note(self) -> Optional[str]:
        """The line that says what this launch follows, once it is sent, or
        ``None``."""
        if not self.follows:
            return None
        # THE WAY TO START OVER, beside a launch again that took from a run
        # -- a run continued, a run of points' done points taken over; a
        # cold one, or one that took nothing, already did.
        warm = (not self.cold and self.left_nothing_in is None
                and (self.continuation is not None or self.walk is not None))
        return (f"launched{' again' if self.again else ''} {self._where()}: "
                + self._says(would=False)
                + (".  To start it over, launch it again with --cold" if self.again and warm else ""))


@dataclass
class Submission:
    """One submission of a launch -- one scheduler job, or one process here
    -- walking its members, its exact line and every script it needs decided
    in the plan (`job-system.md` § 6.0, step 1)."""
    name: str
    #: The exact line -- what is shown, asked about and sent.
    command: List[str]
    #: Where the line is run.
    cwd: Path
    #: Run here (``bash``, left in the background or waited for,
    #: `LaunchPlan.background`), or handed to the scheduler.
    direct: bool
    members: List[_Member]
    #: The queue prep placed it on (:func:`_placed_by_prep`) -- ``None`` for
    #: a run here, or on a machine with no queues.
    placement: "Optional[_Placed]" = None
    #: The request as sent (:class:`_Sent`) -- a queue's read off its
    #: header, its wall the launch's ``--time`` when restated
    #: (:func:`_sbatch_request`); a run here's, the wall its card states:
    #: what its ``run.json`` records beside the queue, and the job is told
    #: (`job-system.md` § 6.0).  ``None`` for a walk run here, whose members
    #: are each told their own (:func:`_walk_script`).
    sent: Optional[_Sent] = None
    #: What each member says in the results when the submission walks
    #: several (``rides the group``, ``rides the sweep``); ``None`` for one
    #: run, which is the submission itself.
    rides: Optional[str] = None
    #: Where `ask` asks about it, when not where the line is run.
    ask_in: Optional[Path] = None
    #: The header the line sends, where it lies -- its prep's: what the
    #: question and a dry run show the request as (:meth:`LaunchPlan.shown`).
    header: Optional[Path] = None
    #: What a refusal by the scheduler adds to the scheduler's own words.
    refusal_hint: str = ""
    #: Where a walk's members write their output -- a benchmark's trials, a
    #: group's stages, a sweep's points: the one path its script writes and
    #: the plan shows (:func:`_walk_script`).
    log: Optional[Path] = None
    #: The calculation's copy of its machine's record, whose scheduler kind
    #: spelled the line (:func:`_machine_of`) -- ``None`` for a run here.
    machine: Optional[object] = None
    #: The folder, from ``cwd``, the scheduler writes the job's own output
    #: files in -- the header's own (:func:`_sbatch_request`): ``""``, the
    #: run's folder, or a walk's ``launch/`` -- ``None`` for a run here.
    outputs_in: Optional[str] = None
    #: A SEQUENCE OF GROUPS (`job-system.md` § 6.0): ``{"name", "groups":
    #: [{"number", "stages"}], "record"}`` -- its name, its groups in order
    #: and its launch record's path -- its job walking the groups' launches,
    #: no member of its own; ``None`` for every other submission.
    sequence: Optional[dict] = None
    #: What the plan shows before this submission's own line -- a
    #: sequence's: its first group's plan, and each later group said
    #: (:func:`_plan_sequence`).
    preview: List["JobResult"] = field(default_factory=list)

    def scheduler_said(self, job_id: Optional[str],
                       run_dir: Path) -> Dict[str, Optional[str]]:
        """What a member's launch record says of the scheduler the job was
        sent to (`runrecord.write_launch`'s ``scheduler``): its kind, and
        where it writes the job's error file from the member's own folder
        ``run_dir`` -- the file the run door reads for how it ended the job
        (`scheduler.md` R16); the file unnamed when the job's id was not
        read."""
        return self.machine.kind.said_of_job(
            job_id, Path(self.cwd) / self.outputs_in, run_dir)

    @property
    def domain(self) -> Optional[str]:
        """The NAME of the queue prep placed it on."""
        return self.placement.name if self.placement else None

    def request(self) -> Tuple[str, ...]:
        """The request the line sends -- its header's directive lines, as
        its prep wrote them (`Kind.directive_lines_of`), with the wall the line
        restates in place of the header's, said so: the scheduler takes the
        line's over the header's, so that is the wall sent (`scheduler.md`
        R9); ``()`` for a run here, or a header not written."""
        if self.direct or self.header is None or not self.header.is_file():
            return ()
        kind = self.machine.kind
        lines = kind.directive_lines_of(
            self.header.read_text(errors="replace"))
        if self.sent is not None and self.sent.restated:
            said = kind.directive("wall", wall=self.sent.time)[0]
            for i, line in enumerate(lines):
                had = kind.directive_value("wall", [line])
                if had is not None and had != self.sent.time:
                    lines[i] = (f"{said} (this launch's --time; the header "
                                f"says {had})")
        return tuple(lines)


@dataclass(frozen=True)
class Inside:
    """A GROUP'S LAUNCH INSIDE A SEQUENCE'S JOB (`job-system.md` § 6.0, *A
    sequence of groups*): the sequence's name, its launch record, and the
    job's address -- a queue job's id, or a walk run here's
    ``<host>-<pid>`` -- as its walk types them (``--in-sequence``,
    ``--in-job``)."""
    name: str
    record: object
    job: str

    @classmethod
    def of(cls, base, name: str, job: str) -> "Inside":
        """Read the sequence's launch record from the calculation's
        `launch/` (`sequence.read_record`); a record not there or not
        reading refused (R-L46)."""
        from ..runfiles import GroupNames
        from .sequence import SequenceError, read_record, record_path
        try:
            rec = read_record(record_path(base, GroupNames(name)))
        except (SequenceError, ValueError) as exc:
            raise SubmitError(f"--in-sequence {name}: {exc} -- a sequence's "
                              f"own launch types it.")
        return cls(name=name, record=rec, job=str(job))

    @property
    def in_a_queue_job(self) -> bool:
        """Whether the job it rides was sent to a queue: then every run
        inside it is told the JOB's wall, counted from the job's start, as
        the members of any walk sent to a queue are -- never its own card's
        (`running-a-job.md` § 3.6)."""
        return self.record.mode == "submit"

    def run_said(self, m) -> Dict[str, object]:
        """What member ``m``'s launch record says of the job it rides: the
        sequence's record's (`sequence.Record.run_said`), with the
        sequence's name."""
        said = self.record.run_said(job_id=self.job, run_dir=m.run_dir,
                                    base=m.base)
        return {**said, "sequence": self.name}


@dataclass
class LaunchPlan:
    """One launch, whole, decided before anything is sent
    (`job-system.md` § 6.0, step 1): its submissions, the trials passed
    over, what the send writes and the files read where they lie -- shown,
    asked, and then sent as it is (:func:`send_launch`)."""
    base: Path
    mode: str
    submissions: List[Submission]
    #: Trials passed over by name -- measured before -- by a walk, here or
    #: a queue's shelves, and by a question to the scheduler.
    skipped: List[JobResult] = field(default_factory=list)
    #: What the send writes before anything goes: an attempt a re-launch
    #: opens and what is copied into it (`materialize.prepare_attempt`, the
    #: one opener), a shelf's or a chain's scripts.
    writes: Plan = field(default_factory=Plan)
    #: Each file read where it lies, as it was found -- every member's deck,
    #: run script and header (`planned.found`).
    reads: List[str] = field(default_factory=list)
    #: A submission the scheduler refuses leaves the rest to go -- a
    #: benchmark's shelves, each measuring on its own -- or ends the launch.
    tolerant: bool = False
    #: The same plan, made again from the folder as it is now -- the send's
    #: check (§ 6.0, step 4).
    remake: Optional[Callable[[], "LaunchPlan"]] = None
    #: What the verb was told -- the kind, the stage, the trial, the mode and
    #: where it came from, the queue's source, which config files answered
    #: -- written on each of this launch's lines in the ledger.
    told: Dict[str, object] = field(default_factory=dict)
    #: Whether this launch writes its decisions down: a dry run writes
    #: nothing, the ledger included (§ 6.0, step 3), and neither does the
    #: plan the send makes again to compare.
    records: bool = True
    #: The queue the work goes to and where that came from -- the queue its
    #: prep recorded (:func:`_the_queue`); ``(None, None)`` for a run here
    #: or a machine with no queues.
    queue: Tuple[Optional[str], Optional[str]] = (None, None)
    #: A run here started and left to run -- a run here's default; waited
    #: on under ``launch --foreground``, and the question's third answer
    #: takes the other way (`job-system.md` § 6.0): the send returns once
    #: the process exists; its output is in the files its scripts write
    #: (the run's runwrap log, a walk's log), and `status` follows it.
    background: bool = False
    #: A GROUP'S FIRST LAUNCH saves the folder's state at the send, before
    #: anything is written (`job-system.md` § 6.0, step 4): what the save's
    #: note says it is before (``launch task group 2``) -- ``None`` for a
    #: launch again.
    save_before: Optional[str] = None
    #: The state that save made or stood at, said (`checkpoint.Kept.said`).
    saved: Optional[str] = None
    #: The calculation's engine, which the save reads its ignores by.
    engine: Optional[str] = None
    #: A GROUP'S LAUNCH INSIDE A SEQUENCE'S JOB (:class:`Inside`): each run
    #: it sends records that job, and it adds its runs to that job's
    #: address instead of writing its own (`job-system.md` § 6.0).
    inside: Optional["Inside"] = None
    #: QUESTIONS ASKED BEFORE THE PLAN -- which group to launch -- each a
    #: ledger line's facts, written with the send's own question: after the
    #: save, so the state saved holds no line of this launch, as it holds
    #: none of a prep (§ 5.0, checkpoint 7).
    held: List[dict] = field(default_factory=list)
    #: THE CALCULATION A TASK'S LAUNCH FILLS RUNS OF, as the verb opened it
    #: (A16): the event ``filled`` raised on each run it fills
    #: once the plan is carried out (`job-system.md` § 6.0, step 4) --
    #: ``None`` for a benchmark's, and for a sequence's job, whose groups
    #: each fill their runs at their turn.
    calc: object = None

    def record(self, decision: str, **facts) -> None:
        """One of this launch's decisions, written down (§ 6.0, step 5;
        :func:`_record`)."""
        if self.records:
            _record(self.base, self.told, decision, **facts)

    def asked(self, said) -> None:
        """The questions this launch put, as asked, with their answers --
        those held from before the plan, then the send's own."""
        for facts in self.held:
            self.record("question", **facts)
        self.held = []
        self.record("question",
                    about=("submit" if self.mode == "submit" else
                           "run here, in the background" if self.background
                           else "run here, in the foreground"),
                    answer=said.words)

    def made_from(self) -> List[str]:
        """What this plan was made from, line by line -- each submission's
        line and where it runs, each member and what it follows, every file
        the send writes or copies, every file read where it lies.  The send
        makes the plan again and compares (§ 6.0, step 4)."""
        out = [f"{r.name}: {r.shown}" for r in self.skipped]
        for s in self.submissions:
            out.append(f"{s.name}: {' '.join(s.command)} "
                       f"(in {rel_to(self.base, s.cwd)})")
            out += [m.said() for m in s.members]
        out += [line.replace(f"{self.base}{os.sep}", "")
                for line in self.writes.described()]
        return out + list(self.reads)

    def identity(self) -> str:
        """THE PLAN'S NAME, from the lines the send compares
        (:meth:`made_from`) -- what a page shown this plan names at its Send
        (`job-system.md` § 6.0, *From the Jobs tab*), as Task setup's Prep
        names its preview's (`planned.named_by`)."""
        return named_by(self.made_from())

    def shown(self) -> List[JobResult]:
        """The plan as the question and a dry run show it: the trials passed
        over, what each member follows,
        each submission's exact line and queue, and the members riding
        it."""
        out: List[JobResult] = list(self.skipped)
        for s in self.submissions:
            out += list(s.preview)
            out += [JobResult(m.name, [], "takes", said=m.would())
                    for m in s.members if m.follows]
            out.append(JobResult(s.name, s.command, "planned",
                                 domain=s.domain, request=s.request()))
            if s.rides:
                # EACH MEMBER WITH THE COUNTS ITS WALK HANDS IT (`-np`,
                # `-omp`, :func:`_counts_of`) -- what runs it is seen too.
                out += [JobResult(m.name, [], "rides",
                                  said=" ".join([s.rides] + _counts_of(
                                      m.job.resources)))
                        for m in s.members]
        return out


#: `--gather` AT A FIRST LAUNCH: nothing to take anew -- the first launch
#: gathers, and a flag that would not be read is refused by name.
GATHER_AT_FIRST = ("--gather takes a stage's inputs anew when it is launched "
                   "again; its first launch gathers them from each upstream "
                   "stage's newest run already.")


def _no_run_open(who: str, container: Path, base: Path,
                 way_on: str) -> SubmitError:
    """THE REFUSAL OF A STAGE OR A TRIAL WITH NO RUN OPEN (R-L28): it runs
    in its run, never in its own folder, which would launch it with no
    `run.json` written and leave it silently launchable again
    (`project-layout.md` § 1.5, § 1.6.2); ``way_on`` opens one."""
    return SubmitError(
        f"{who}: no run is open under {rel_to(base, container)}/ -- it runs "
        f"in run-<n>, never in its own folder.  To open it, " + way_on)


def _read_back(folder: Path, base: Path) -> str:
    """The line that reads what a benchmark's trials measured -- `summarize
    bench` on the stage its sweep measures (`materialize.bench_stage_of`),
    asked of a folder of the sweep's."""
    from .materialize import bench_stage_of
    stage = bench_stage_of(folder)
    return (_cmd("summarize", BENCH, stage, base=base) if stage
            else f"`summarize {BENCH}` on the sweep's stage")


def _redo(calc, job) -> str:
    """How a prepared stage is changed -- the one way back
    (`ready.way_back`), asked of its runs."""
    from .ready import way_back
    return way_back(job.name, calc=calc, launched=ever_launched(calc, job))


def _prep_files_back(run: Path, writes: Plan) -> None:
    """A FIRST LAUNCH'S RUN, emptied whole, given back the progress logs
    prep moved into it (`prep._move_progress_channel_into`), each as it
    lies -- the one kind of file prep puts in a run that the opener does not
    bring from the stage's folder (`job-system.md` § 6.0, step 4); the
    catalogue's progress roles say which (`runfiles.progress_roles`)."""
    from ..runfiles import progress_roles, role_of
    roles = set(progress_roles())
    for path in sorted(Path(run).rglob("*")):
        if (path.is_file() and role_of(path.name) in roles
                and not writes.is_file(path)):
            writes.bytes(path, path.read_bytes())


def _plan_trial(jobset: JobSet, base: Path, job, *, mode: str,
                named: bool = False):
    """Where a benchmark's trial runs -- a :class:`_Member` -- or, measured
    before, the result that passes it over by name.  A TRIAL is immutable
    once launched (`project-layout.md` § 1.5): a walk -- here, or a queue's
    shelves -- and a question to the scheduler pass the measured ones over;
    one the person NAMED (``named``) is refused when it is sent or run here,
    and a question to the scheduler says it already ran."""
    from ..runrecord import launch_record_path
    names = run_names(jobset, job)
    container = base / job_dir_names(jobset)[job.name]
    # WHERE A TRIAL'S FILES ARE: its run (`project-layout.md` § 1.5a), the
    # one answer every reader asks (`materialize.latest_attempt`), opened by
    # its benchmark's prep.
    where = latest_attempt(container)
    if where is None:
        raise _no_run_open(f"trial {job.name!r}", container, base,
                           rollback("the benchmark's prep", base=base))
    if newest_launched(container) != where:
        return _Member(job, container, where, where, names=names, base=base)
    if mode == "ask" or not named:
        return (JobResult(job.name, [], "already run") if mode == "ask"
                else JobResult(job.name, [], "skipped",
                               said="skipped -- already launched"))
    said = launch_record_path(where)
    raise SubmitError(
        f"trial {job.name!r}: already launched -- {said} records it.  A "
        f"trial measures its point ONCE (immutable once it has run).\n"
        f"  read what it measured:\n    {_read_back(container, base)}\n"
        f"  measure it again -- a prepared benchmark is not prepared again"
        f": "
        + rollback("the benchmark's prep", base=base))


def _plan_member(calc, job, *, writes: Plan,
                 cold: bool = False, from_attempt: Optional[str] = None,
                 gather: bool = False) -> "_Member":
    """**THE MEMBER PLANNER** -- one stage of a task: where it runs and what
    it takes, its run decided and filled in ``writes`` (the send writes it,
    never before the person has said yes), every refusal before anything is
    sent (`job-system.md` § 6.0, step 1).  Every launch asks it: a stage
    alone, and each member of a group.

    THE RUN'S LAYOUT DECIDES HOW IT IS FILLED, never the kind: one run
    folder (``run-<n>/``, `materialize.prepare_attempt`); or a RUN OF
    POINTS (`execution/runs-of-points.md`) -- one run folder with a folder
    per point (`materialize.open_sweep_run`), which
    the points' walk then sends (:func:`_points_walk`).  Whether it was
    launched is its launch record's answer (`materialize.ever_launched`).

    Its FIRST LAUNCH takes what it builds on (:func:`_first_launch`); a
    stage LAUNCHED BEFORE goes again, however it ended (user, 2026-10-07:
    *"run continue warm or cold is user's decision"*), from its newest
    launched run (:func:`_launch_again`).  ``calc`` is the calculation as
    the launch opened it (A16) -- its whole plan, never a set narrowed to
    what one launch sends; ``cold``, ``from_attempt`` and ``gather`` what
    was said at the launch."""
    import functools
    jobset, base, task = calc.jobset, Path(calc.base), calc.task
    names = run_names(jobset, job)
    member = functools.partial(_Member, base=base, names=names)
    container = job_folder(calc, job)
    older = calc.older_prep(job.name)
    if older is not None:
        # A JOB AN OLDER MOLBUILDER PREPARED (`Calculation.older_prep`),
        # launched before or not: launch acts on what prep wrote, so its
        # group is prepared again -- said once, before any run is opened, in
        # the words `status` gives its group's step (`ready.readiness` for a
        # stage never launched, `runstatus._steps` for one launched;
        # `job-contracts.md` § 6.1b, *Refused at acting*).
        from .commands import prep_of
        raise SubmitError(f"{older} --\n"
                          + block(prep_of([job.name], calc=calc)))
    if latest_attempt(container) is None:
        raise _no_run_open(f"stage {job.name!r}", container, base,
                           _redo(calc, job))
    first = not ever_launched(calc, job)
    # WHAT THE LAUNCH WAS TOLD, each flag where it is read: `--gather` takes
    # a rung's inputs anew, when it is launched again; `--from` and
    # `--gather` are two answers.
    from .ladder import inputs_of
    inputs = inputs_of(task)
    if gather and inputs is None:
        raise SubmitError(
            "--gather takes a stage's inputs anew from the stages upstream, "
            "where its kind names them, and this calculation's stages take "
            "none.")
    if gather and not inputs(task, job.name):
        raise SubmitError(
            f"--gather takes a stage's inputs anew from the stages upstream, "
            f"and {job.name} takes none -- it is launched again without it"
            f".")
    if first and gather:
        raise SubmitError(GATHER_AT_FIRST)
    if not first and from_attempt and gather:
        raise SubmitError(
            "--from and --gather are two answers to one question: --from "
            "names the run an independent stage continues from, --gather "
            "takes a stage's inputs anew from the stages upstream"
            ".")
    points = _a_sweep(calc, job.name)
    if first:
        return _first_launch(calc, job, member=member,
                             container=container, points=points,
                             writes=writes, cold=cold,
                             from_attempt=from_attempt)
    return _launch_again(calc, job, member=member,
                         container=container, points=points,
                         writes=writes, cold=cold, from_attempt=from_attempt,
                         gather=gather)


def _first_launch(calc, job, *, member, container: Path,
                  points: bool, writes: Plan, cold: bool, from_attempt) -> "_Member":
    """``job``'s stage's FIRST LAUNCH (`job-system.md` § 6.0, step 1): what
    it takes, from the ready door -- the one door per kind, every kind's
    refusal with it (`ready.first_launch_takes`): the stage before it's
    newest run, which must have finished, ``from_attempt`` a run named,
    ``cold`` none; a rung's gather, each point its own --
    refused before anything is sent while an upstream has not finished
    (R-L11); and its
    first run filled: prep's run, emptied whole, prep's own files put back
    as they lie (:func:`_prep_files_back`), and given what it takes now,
    with its record (`project-layout.md` § 1.6.3)."""
    from .materialize import open_sweep_run, prepare_attempt
    from .ready import first_launch_takes
    base = Path(calc.base)
    stage = job.name
    cont, got, why = first_launch_takes(calc, stage,
                                        from_attempt=from_attempt, cold=cold)
    if why:
        raise SubmitError(why)
    if points:
        # A RUN OF POINTS: prep's run, each point given its own gather --
        # none for a kind whose run takes nothing (a vibration's calls
        # build on each other inside the run,
        # `engines/vibration-siesta-run.md`) -- and, continuing from another
        # stage's run, the points its kind carries taken over from it by the
        # walk (a sweep's later stage, the first stage's relaxation, § 5.9),
        # the run recording the run it continues from.
        sweep = open_sweep_run(calc, stage, plan=writes)
        _prep_files_back(sweep.dir, writes)
        took, gathered = _gather_sweep(base, sweep.dir, sweep.points,
                                       got or [], writes)
        return member(job, container, sweep.dir, sweep.dir,
                      label=stage, first=True, cold=cold, continuation=cont,
                      points=list(sweep.points), took=took, hands=gathered)
    try:
        opened = prepare_attempt(
            calc, stage,
            continue_from=(cont.source if cont is not None else None),
            cold=cont is None,
            named=cont is not None and not cont.by_default,
            carry=(list(cont.carries) if cont is not None
                   and cont.carries is not None else None),
            plan=writes)
    except ValueError as exc:
        raise SubmitError(f"{stage}: {exc}") from None
    _prep_files_back(opened.dir, writes)
    inputs = [(src, fn) for _pt, ins in (got or ()) for src, fn in ins]
    gathered = gather_into(base, opened.dir, inputs, writes)
    _shares(calc, job, container, opened.dir, None, None, writes)
    # READ FROM THE STAGE'S OWN FILES, prep's -- what its run is emptied and
    # filled from at the send -- as a launch again reads them.
    return member(job, container, opened.dir, container,
                  first=True, cold=cold, continuation=cont,
                  hands=_hands(opened.hand, gathered),
                  took=_took(inputs))


def _took(inputs, point=None) -> List[dict]:
    """What a run took from upstream, a row per file: ``(source, file)`` pairs
    as a member records them -- at ``point``, or the run whole."""
    return [{"file": fn, "from": src, "point": point} for src, fn in inputs]


def _warm_impossible(stage: str, source, why, *, base) -> "SubmitError":
    """A STAGE LAUNCHED AGAIN WARM WHOSE LATEST RUN'S INDEX DOES NOT READ
    (`job-system.md` R-L21) -- a run of points: said in the record's own
    words, with the cold launch, which reads none."""
    return SubmitError(
        f"{stage}: launched again warm, it continues from {source} -- which "
        f"is impossible here:\n  {why}\n  Launch it again cold instead:\n"
        + block(launch_lines(TASK, stage, base=base,
                                  typed=(("--cold", True),))))


def _launch_again(calc, job, *, member, container: Path,
                  points: bool, writes: Plan, cold: bool, from_attempt,
                  gather) -> "_Member":
    """A STAGE LAUNCHED BEFORE, launched again (`job-system.md` § 5.4, *A
    stage launched again*): warm by default -- the next run from its newest
    launched run (`materialize.newest_launched`; a newest run a refused send
    opened is filled anew), a run of points taking over
    each point done there -- or ``cold``, taking nothing from a run of its
    own: the next run opened empty but for the stage's files and the inputs
    its kind gathered.  A newest run that has ended and left nothing to go
    on from starts it from the beginning, said so; one still going that
    holds none of the files it takes yet is refused by the opener, named
    still going (R-L47).  It takes its inputs anew when
    asked -- ``--from`` a run of the stage it builds on, ``--gather`` a
    rung's upstream -- checked against the description as a first launch
    is."""
    from .materialize import open_sweep_run, prepare_attempt
    base = Path(calc.base)
    stage = job.name
    ran = newest_launched(container)
    if points:
        # A RUN OF POINTS LAUNCHED AGAIN: its inputs its kind's -- what the
        # newest launched run gathered, or gathered anew; warm, the run
        # continues from it, read at the point (the walk takes each point
        # done there over); a run named by `--from`, where the stage
        # continues from another, the points its kind carries taken over
        # from it.
        cont = None
        if from_attempt:
            # A RUN NAMED: the points its kind carries taken over from it
            # anew, nothing of the stage's own runs (`job-system.md` § 5.4).
            from .ready import first_launch_takes
            cont, _got, why = first_launch_takes(calc, stage,
                                                 from_attempt=from_attempt,
                                                 cold=cold)
            if why:
                raise SubmitError(why)
        got = _gathered_now(calc, stage) if gather else None
        sweep = open_sweep_run(calc, stage, plan=writes)
        took: List[dict] = []
        if gather:
            took, hands = _gather_sweep(base, sweep.dir, sweep.points, got,
                                        writes)
        else:
            hands = _carry_sweep_gather(ran, sweep.dir, sweep.points, writes,
                                        base=base, stage=stage)
        # THE RUN CONTINUES FROM A RUN NAMED, or warm from the stage's
        # newest launched run (rule 3) -- said by the walk, which knows
        # what it takes from it (:func:`_points_walk`).
        return member(job, container, sweep.dir, ran,
                      label=stage, again=True, cold=cold, continuation=cont,
                      points=list(sweep.points), ran=ran, took=took,
                      hands=hands)
    took = []
    carry = None
    if from_attempt:
        # A RUN NAMED, taken anew (`job-system.md` § 5.4): the one door a
        # first launch asks, and a run of points' launch again -- what
        # cannot be taken is refused (a transport rung, a run that is not
        # this calculation's, a vibration's, one holding none of the files
        # it would take).
        from .ready import first_launch_takes
        cont, _got, why = first_launch_takes(calc, stage,
                                             from_attempt=from_attempt,
                                             cold=cold)
        if why:
            raise SubmitError(why)
        source, named_by = cont.source, True
        carry = list(cont.carries) if cont.carries is not None else None
    else:
        cont = relaunch(calc, job, cold=cold, ran=ran)
        source, named_by = (cont.source if cont is not None else None), False
    inputs = None
    if gather:
        # THE INPUTS ANEW (`job-system.md` § 5.4, R-L11): the upstreams'
        # newest runs, under the gather's gates.
        got = _gathered_now(calc, stage)
        inputs = [(src, fn) for _pt, ins in got for src, fn in ins]
    nothing = None
    if (source is not None and not named_by
            and ended_with_nothing(calc, stage, ran, state=cont.state)):
        # ITS LATEST RUN HAS ENDED AND LEFT NOTHING TO GO ON FROM, its state
        # asked first: it starts from the beginning, said so (`job-system.md`
        # § 5.4, the one definition).  One still going goes on from what it
        # has left so far -- the opener refuses it holding none yet (R-L47).
        nothing, source, cont = source, None, None
    try:
        # THE ONE OPENER, planned (`project-layout.md` § 1.6.2): the next
        # run, the stage's files and what it carries from ``source`` --
        # nothing, cold.
        # Its state as the launch read it, handed on: asked once.
        opened = prepare_attempt(calc, stage,
                                 continue_from=source, cold=source is None,
                                 named=named_by, carry=carry, plan=writes,
                                 state=cont.state if cont else None,
                                 detail=cont.detail if cont else None)
    except ValueError as e:
        raise SubmitError(f"{stage}: {e}") from e
    # WARM, THE STAGE'S OWN FILES STAND: what it carries from its own run
    # is not taken from the gather too (a device's `.DM`).
    own = set(opened.copied)
    if inputs is not None:
        inputs = [(src, fn) for src, fn in inputs if fn not in own]
        gathered = gather_into(base, opened.dir, inputs, writes)
        took = _took(inputs)
    else:
        gathered = _carry_the_gather(ran, opened.dir, writes, base=base,
                                     stage=stage, keep=own)
    _shares(calc, job, container, opened.dir, None, ran, writes)
    # READ FROM THE STAGE'S OWN FILES, prep's -- what the new run is filled
    # from (`materialize.prepare_attempt`), so the deck checked, the header
    # shown and the line sent are one.
    return member(job, container, opened.dir, container,
                  again=True, cold=cold, continuation=cont, ran=ran,
                  hands=_hands(opened.hand, gathered), took=took,
                  left_nothing_in=nothing)


def _carry_the_gather(source: Path, target: Path, writes: Plan, *,
                      base: Path, stage: str, keep=(),
                      record_only: bool = False) -> Optional[HandOver]:
    """A rung launched again takes the inputs its kind gathered
    for ``source`` -- a run, or a point of one -- one hand-over into
    ``target``, a run of ``stage`` or a point of one: each file from
    the run its record names, with that record (`.gathered-from`): what a
    stage builds on is decided at its first launch, and taken anew only
    when asked (``--gather``, `job-system.md` § 5.4).  ``keep`` are the
    files ``target`` takes from the stage's own run, warm, which stand:
    warm is its own latest run (a device's `.DM`), and the gather gives
    what it does not carry itself.  ``record_only``: a run of points' own
    record, its points holding the files (:func:`_gather_sweep`).  Returns
    the hand-over; ``None`` for a run that gathered nothing.

    WHAT A RUN CARRIES is its own record and, for an input it kept from the
    run before it (warm, so its record does not list it), what that run
    carries -- one hop at a time through the run it continued from
    (`runrecord.carried_gather`): a device
    launched warm, then cold, still takes the seed's density its first
    launch gathered (`job-system.md` § 5.4, *either way a transport rung
    keeps the inputs its first launch gathered*)."""
    from ..runrecord import carried_gather
    took = tuple((src, fn) for src, fn in carried_gather(base, source)
                 if fn not in keep)
    for src, fn in took:
        # FROM THE RUN THE RECORD NAMES, never from the source run's own
        # folder: a run is immutable (`project-layout.md` § 1.5), while the
        # engine overwrites a gathered input in the folder it runs in
        # (TranSIESTA writes its own density over the seed's `.DM`) --
        # copied from there, a cold launch would start warm under a record
        # naming the seed.
        if not (src.path(base) / fn).is_file():
            raise SubmitError(
                f"{rel_to(base, source)}: {fn}, gathered for it from {src}, is "
                f"not there -- launched again, the stage takes the inputs "
                f"gathered for its run, and they are gone.  Gather them "
                f"anew, from the newest runs upstream:\n"
                + block(launch_lines(TASK, stage, base=base,
                                     typed=(("--gather", True),))))
    return gather_into(base, target, took, writes, record_only=record_only)


def _the_queue(jobs) -> Tuple[Optional[str], Optional[str]]:
    """``(queue, its source)`` -- the queue the work's prep recorded
    (:func:`_placed_by_prep`), or ``(None, None)`` where it placed none."""
    placed = _placed_by_prep(jobs)
    return (placed.name, "its prep") if placed else (None, None)


# --------------------------------------------------------------------- #
#  the entry: plan, ask, send (`job-system.md` § 6.0)                   #
# --------------------------------------------------------------------- #

def _record(base: Path, told, decision: str, **facts) -> None:
    """A launch's decision in the calculation's ledger -- every refusal, the
    question and its answer, each submission as it goes -- written by the
    entry, whichever door called (`execution/architecture.md` § 2.1, floor
    7: `prep`'s and `launch`'s entries append their own) -- of the
    calculation the verb opened (`calculation.open`), the one a launch has."""
    from .ledger import record
    record(base, "launch", decision, **{**dict(told or {}), **facts})


#: WHERE A LAUNCH'S MODE CAME FROM, in the record of what the verb was told
#: (``told["mode_source"]``, on every ledger line): typed on its line --
#: or sent by the Jobs tab, as its button's `--mode` -- or molbuilder.json's
#: ``launch.mode`` (`configuration.md` § 4).
MODE_TYPED = "--mode flag"
MODE_CONFIGURED = "launch.mode (config)"


def launch_told(kind: str, *, stage, group, mode: Optional[str], flags,
                trial=None, **more) -> Dict[str, Any]:
    """WHAT A LAUNCH WAS TOLD -- the record on every line it writes in the
    ledger (:func:`plan_launch`'s ``told``), its keys in one order, the
    terminal's and the Jobs tab's alike (`web/tabs.md` § 4a: a click and a
    typed line write the same lines): the kind, the stage and the group
    named, a benchmark's trial, the mode, the flags as typed -- then
    ``more``, what the caller knows by then (where the mode came from, the
    config files that answered), which the terminal fills in as it learns
    it."""
    return {"kind": kind, "stage": stage, "group": group, "trial": trial,
            "mode": mode, "flags": flags, **more}


@_acting("launch")
def plan_launch(calc, *, mode: str,
                bench: "Optional[Tuple[JobSet, Path]]" = None,
                only: Optional[str] = None,
                side: Optional[str] = None,
                time_s: Optional[int] = None,
                trial_timeout_s: Optional[int] = None,
                told: Dict[str, object],
                record: bool = True,
                cold: bool = False,
                group: Optional[int] = None,
                from_attempt: Optional[str] = None,
                gather: bool = False,
                background: bool = False,
                held: Sequence[dict] = (),
                groups: Sequence[int] = (),
                inside: Optional[Inside] = None) -> LaunchPlan:
    """STEP 1 of `job-system.md` § 6.0 -- the whole launch of ``calc``, the
    calculation as the verb opened it (A16): its plan, or a benchmark's
    (``bench``: its set and the bench container it was read from) -- planned
    with nothing written: the work, its submissions and their members, the
    gates, the queue, the exact lines and every script the send will write.
    A refusal can only come from here, and every one is written down: the
    readers' own (a record that does not read, R-L21; a description, a
    template or a machine's record a step refuses) said in their words.

    ``mode`` is ``"submit"`` (the header prep wrote, sent to the scheduler),
    ``"ask"`` (the same line, asked about -- its kind's ``ask``)
    or ``"direct"`` (``bash`` here, the members in order; ``background``
    leaves it running, the default of the verb's run here, and otherwise the
    send waits for it -- `job-system.md` § 6.0).  ``only``
    names ONE job -- a ladder's stage (the only case: stages do not chain,
    `project-layout.md` § 1.6) or a sweep's trial -- by its name or ``#N``.
    The queue is the one the work's prep recorded; ``time_s`` is a submitted
    job's wall as the launch restates it, the one value a launch may
    (`commands.LAUNCH_FLAGS`); ``side`` (``"cpu"`` / ``"gpu"``) and
    ``trial_timeout_s`` are a grouped bench's.  ``held`` are the questions
    the verb asked before the plan (which group, which stage), each with its
    answer: written before a refusal, and otherwise after the send's save
    (``LaunchPlan.held``, § 6.0, step 4).
    ``told`` is what the verb was told -- the launch's ``kind``, ``stage``
    and ``trial``, and its ``flags`` as typed among it -- written on each of
    the launch's lines in the ledger, and said again by a refusal that
    offers the launch in another mode; required, so a library caller says
    what it launches as the verb does.  ``record`` is false for a dry run,
    which writes nothing (§ 6.0, step 3) -- a refusal is written down
    otherwise.  ``group``: a group of the description, by its number --
    its stages sent as its one job (`engines/stages.md` § 2,
    `project-layout.md` § 1.6.6).  ``from_attempt``, ``cold`` and
    ``gather`` speak for ONE stage (``only``, or a group holding one): at
    its first launch, the run it continues from and ``cold`` none; launched
    again, ``cold`` nothing of its own, ``from_attempt`` a run of the stage
    it builds on and ``gather`` a rung's inputs, taken anew
    (`job-system.md` § 5.4).  ``groups``, two or more: ONE job launching
    each in turn (:func:`_plan_sequence`, `job-system.md` § 6.0, *A
    sequence of groups*); ``inside``, a group's launch inside such a job
    (:class:`Inside`).

    THE WORK IS READ OFF WHAT IS LAUNCHED.  A sweep with no trial named,
    sent to (or asked of) a scheduler, goes as ONE job per resource shelf
    (`generator.md` § 4.3a) -- never as one job per trial, which would hand
    the scheduler a sweep at once: *"SLURM should never submit jobs in
    parallel.  Submission is manual and one by one"* (user, 2026-08-10); a
    sweep run here walks its unlaunched trials in one submission, as a
    shelf does on a queue; a transport sweep's per-point rung goes as one
    job walking its points; a stage and a named trial, one submission each.
    """
    base = Path(calc.base).resolve()
    # WHAT THE VERB GAVE, kept as given: the send makes the plan again from
    # the folder as it is with exactly these (§ 6.0, step 4).
    asked = dict(mode=mode, only=only, side=side, time_s=time_s,
                 trial_timeout_s=trial_timeout_s, told=told, cold=cold,
                 group=group, from_attempt=from_attempt, gather=gather,
                 background=background, groups=tuple(groups), inside=inside)
    try:
        # THE CALCULATION'S COPY OF ITS MACHINE'S RECORD READS, FIRST, for
        # every door in every mode (`configuration.md` M-3): a copy that does
        # not read is refused in its own words before any member is planned
        # -- and read ONCE for the whole launch (§ 3.2, *the machine*).
        machine = _machine_of(base)
        jobset = calc.jobset if bench is None else bench[0]
        # A GROUP'S LAUNCH INSIDE A SEQUENCE'S JOB plans as a reader inside
        # that job (`joblist.inside`): the runs its job holds read by their
        # own files -- the gather's gates among them.
        from ..joblist import inside as _inside_job
        with _inside_job(inside.job if inside is not None else None,
                         inside.name if inside is not None else None):
            plan = _planned(calc, jobset, machine=machine, mode=mode,
                            only=only, side=side, time_s=time_s,
                            trial_timeout_s=trial_timeout_s, told=told,
                            cold=cold, group=group,
                            from_attempt=from_attempt, gather=gather,
                            groups=groups, inside=inside)
    except SubmitError as exc:
        if record:
            for facts in held:
                _record(base, told, "question", **facts)
            _record(base, told, "refused", reason=str(exc))
        raise
    except _refusal_kinds() as exc:
        # A READER'S REFUSAL, wherever the plan met it -- a record that does
        # not read (R-L21), a description or plan written before a rule, a
        # step's own -- is the launch's, in its reader's words, written down
        # like every refusal: one catch, not one per reader (A16: a
        # boundary translates the kind into its own).
        if record:
            for facts in held:
                _record(base, told, "question", **facts)
            _record(base, told, "refused", reason=str(exc))
        raise SubmitError(str(exc)) from None

    def again() -> LaunchPlan:
        # THE FOLDER AS IT IS NOW (`job-system.md` § 6.0, step 4): the
        # calculation opened again -- its description, template and plan --
        # and a benchmark's set read again from its container, so anything
        # changed since the plan is seen; planned with what the verb gave.
        from ..calculation import NotACalculation
        from ..calculation import open as open_calculation
        from .model import JobSet
        try:
            # THE DOOR'S OWN REFUSALS: not a calculation, or a record that
            # does not read (`calculation.open`, its readers' ValueErrors) --
            # opened as the launch first opened it: a prepared stage as
            # prepared (`job-system.md` § 3), a benchmark's from its
            # description.
            fresh = open_calculation(base, as_prepared=bench is None)
            again_bench = (None if bench is None
                           else (JobSet.of(bench[1]), bench[1]))
        except (NotACalculation, OSError, ValueError) as exc:
            raise SubmitError(str(exc)) from None
        gone = (bench[1] if again_bench is not None and again_bench[0] is None
                else base if bench is None and fresh.jobset is None else None)
        if gone is not None:
            raise SubmitError(f"the plan in {gone} is gone")
        return plan_launch(fresh, bench=again_bench, record=False, **asked)

    plan.remake = again
    plan.inside = inside
    plan.held = list(held)
    plan.told, plan.records = dict(told), record
    # the queue's source is the entry's decision, on every line
    plan.told.update(domain=plan.queue[0], domain_source=plan.queue[1])
    plan.background = bool(background) and mode == "direct"
    return plan


def _refusal_kinds() -> tuple:
    """What the readers a plan asks raise for the person to fix, each its
    own kind, said as the launch's refusal (:func:`plan_launch`): a record
    of a run that does not read (R-L21), a plan's job no file can be named
    for (`naming.NamingError`), and a calculation's own
    `warm-files.toml` that does not read (`warmfiles.WarmFilesError`), and
    what the description's readers refuse, as prep says it
    (`errors.PrepError`: a rung's gather, the composed junction a kind's
    facts are read from) -- never a plain error of code, which stays one."""
    from ..warmfiles import WarmFilesError
    from .errors import PrepError
    from .naming import NamingError
    return (LaunchRecordError, NamingError, WarmFilesError, PrepError)


def _planned(calc, jobset: JobSet, *, machine, mode, only, side, time_s,
             trial_timeout_s, told,
             cold: bool = False, group=None, from_attempt=None,
             gather: bool = False, groups: Sequence[int] = (),
             inside: Optional[Inside] = None) -> LaunchPlan:
    """:func:`plan_launch`'s body -- the plan, or the refusal it records;
    ``calc`` the calculation as the verb opened it (A16), ``jobset`` the
    set launched -- its ladder, or a sweep's from its bench container."""
    base = Path(calc.base)
    if only is not None:
        # Through the ONE resolver, so a name and a #N number reach the same
        # job here as at every other surface, and the refusal carries the
        # typeable spellings.
        from ..identity import resolve_stage_ref
        from .naming import stage_refs
        refs = stage_refs(jobset)
        try:
            only = resolve_stage_ref([refs[j.name] for j in jobset.jobs],
                                     only).name
        except ValueError as e:
            raise SubmitError(str(e))

    if len(groups) > 1:
        return _plan_sequence(calc, jobset, groups, machine=machine,
                              mode=mode, time_s=time_s, told=told,
                              one=bool(only or from_attempt or cold
                                       or gather))
    members, number = ((_the_group(calc, group=group, only=only,
                                   one=bool(from_attempt or cold or gather)))
                       if jobset.kind == KIND_LADDER else (None, None))
    if inside is not None and number is not None:
        # THE GROUP THE SEQUENCE WAS SENT WITH, by its members: groups are
        # matched by who they are, never by their number (`job-system.md`,
        # *The task*), so a group prepared again otherwise since the job
        # went is refused here, not launched as another group (R-L46) --
        # the jobs prep formed, never the job request.
        from .group import same_members
        sent = next((g["stages"] for g in inside.record.groups
                     if int(g["number"]) == int(number)), None)
        now = calc.jobset.members(number)
        if sent is None or not same_members(sent, now):
            raise SubmitError(
                f"group {number} is prepared as "
                f"{', '.join(now) or 'none'}, "
                f"and the sequence {inside.name} was sent with "
                f"{', '.join(sent) if sent else 'no such group'} -- it was "
                f"prepared again since the job went, so this group is "
                f"not launched in it.")
    if number is not None:
        # A GROUP A SEQUENCE STILL GOING HOLDS is that job's to launch
        # (`job-system.md` § 6.0, R-L45) -- but by its own walk.
        from .ready import held_by_sequence, held_why
        held = held_by_sequence(calc, number,
                                members=calc.jobset.members(number))
        if held is not None and (inside is None or inside.job != held[0].id):
            raise SubmitError(held_why(number, held, launching=True))
    if members is not None and len(members) == 1:
        only, members = members[0], None

    # THE QUEUE, the one the work's prep recorded (`job-system.md` § 6.0,
    # the placement) -- for the plan's lines and the ledger; each door
    # sends to it.
    domain, source = (_the_queue(
        [j for j in jobset.jobs
         if ((j.name in members) if members
             else (only is None or j.name == only))])
        if mode in ("submit", "ask") else (None, None))
    if members:
        plan = _plan_group(calc, members, mode=mode,
                           time_s=time_s, told=told, number=number, machine=machine,
                           inside=inside)
    elif jobset.kind == KIND_SWEEP and only is None and mode in ("submit", "ask"):
        plan = _plan_shelves(jobset, base, mode=mode, side=side,
                             time_s=time_s, trial_timeout_s=trial_timeout_s,
                             told=told, machine=machine)
    elif jobset.kind == KIND_SWEEP and only is None:
        plan = _plan_bench_here(jobset, base,
                                trial_timeout_s=trial_timeout_s)
    else:
        plan = _plan_stage(calc, jobset, mode=mode, only=only,
                           time_s=time_s, told=told, cold=cold,
                           from_attempt=from_attempt, gather=gather, machine=machine,
                           inside=inside)
    plan.queue = (domain, source)
    plan.engine = jobset.engine
    if number is not None and any(m.first for sub in plan.submissions
                                  for m in sub.members):
        # A GROUP'S FIRST LAUNCH: the save its send makes first (R-L24) --
        # the group named by its members, as every way back names it, and
        # inside a sequence's job, that job and its sequence.
        from .commands import launch_save_note
        from .group import named
        plan.save_before = launch_save_note(named(calc.jobset, number),
                                            inside)
    return plan


def _the_group(calc, *, group, only,
               one: bool) -> Tuple[Optional[List[str]], Optional[int]]:
    """``(members, number)`` of what a task's launch sends, by THE GROUPS
    PREP FORMED (`model.JobSet.groups`; `job-system.md` § 3) -- never the
    job request's again: ``members`` the job's stages in ladder order, as
    the plan names them, when ``group`` names one, else ``None``;
    ``number`` the group launched, or the group ``only`` was prepared in.
    A name in any case is one name.  Refused: a group no prep formed --
    said with the job request's group of that number where it holds one,
    and its prep; ``one`` (``--from`` / ``--cold`` / ``--gather``) for a
    group of several (R-L9); a member's first launch alone while its job
    holds others -- a group goes whole the first time (R-L6); a job holding
    a stage the description no longer holds, launched whole
    (`ready.left_the_description`, R-L7); a job a member of which has no
    row -- removed, its row dropped by a later prep, and described again --
    naming the restore that brings it back as it was (R-L5).  What the job request says now is a
    note beside the launch (`ready.regrouped`), never a refusal."""
    from ..identity import stage_key
    from .commands import launch_lines, prep_of
    from .group import members_of
    jobset, base = calc.jobset, Path(calc.base)

    def not_prepared(stages) -> str:
        # A GROUP NOT PREPARED, its stages named, and the prep of their
        # groups now (R-L5, R-L10).
        return (f"group {group} ({', '.join(f'`{m}`' for m in stages)}) is "
                f"not prepared -- prepare the group first:\n"
                + block(prep_of(stages, calc=calc)))
    if group is None:
        if only is None:
            return None, None
        # ``only`` is a job of the plan: resolved against it (`_planned`).
        job = jobset.job(only)
        if ever_launched(calc, job):
            return None, job.group
        held = members_of(job)
        if len(held) > 1:
            raise SubmitError(
                f"`{only}` was never launched, and its group {job.group} "
                f"holds "
                f"{', '.join(f'`{n}`' for n in held if stage_key(n) != stage_key(only))}"
                f" too -- a group goes whole the first time; a member is "
                f"launched alone only again:\n"
                + block(launch_lines(TASK, base=base, groups=[job.group])))
        return None, job.group
    members = jobset.members(group)
    if not members:
        # NO PREP FORMED IT: the job request's group of that number, where
        # it holds one -- its stages prepared in the jobs prep formed, which
        # launch sends, or its prep -- else the groups prepared.
        request = calc.request
        described = request.members(group) if request is not None else []
        named = ', '.join(f'`{m}`' for m in described)
        sent = sorted({jobset.group_of(m) for m in described} - {None})
        formed = [n for n, _m in jobset.groups()]
        if described and all(jobset.group_of(m) is not None
                             for m in described):
            raise SubmitError(
                f"group {group} of the job request ({named}) is no job prep "
                f"formed: {named} {'was' if len(described) == 1 else 'were'} "
                f"prepared as group {', '.join(map(str, sent))}, which "
                f"launch sends --\n"
                + block(launch_lines(TASK, base=base, groups=sent))
                + f"\nor prepare group {group} as the job request groups it "
                f"now --\n" + block(prep_of(described, calc=calc)))
        raise SubmitError(
            not_prepared(described) if described else
            (f"group {group}: no prep formed it -- the groups prepared are "
             f"{', '.join(map(str, formed)) or 'none'}."))
    # A STAGE THE DESCRIPTION NO LONGER HOLDS is launched by nothing (R-L7).
    from .ready import left_the_description
    gone = left_the_description(calc, group, members)
    if gone:
        raise SubmitError(gone)
    # A MEMBER WITH NO ROW -- removed, its row dropped by a later prep, and
    # described again: the restore is the one way back (R-L5;
    # `project-layout.md` § 4.2).
    rowless = [m for m in members if calc.job(m) is None]
    if rowless:
        from .commands import rollback
        named = ", ".join(f"`{m}`" for m in rowless)
        was = "was" if len(rowless) == 1 else "were"
        raise SubmitError(
            f"group {group} is the job prep formed of "
            f"{', '.join(f'`{m}`' for m in members)}; {named} {was} removed, "
            f"and a later prep dropped its row -- "
            + rollback(f"{named} {was} removed", base=base, prep_anew=False))
    if one and len(members) > 1:
        raise SubmitError(
            f"--from / --cold / --gather speak for one stage, and group "
            f"{group} holds {', '.join(f'`{m}`' for m in members)} -- its "
            f"members each take their default; a member launched again "
            f"alone takes them with --stage.")
    return list(members), group


def _a_sweep(calc, stage: str) -> bool:
    """Whether ``stage`` of ``calc`` is a rung that runs per point, by its
    kind's declaration (`points.rung_points_of`: a transport rung's frames
    and voltages) -- launched as ONE job walking its run's points."""
    from .points import rung_points_of
    return bool(rung_points_of(calc, stage))


def ask_launch(plan: LaunchPlan) -> List[JobResult]:
    """``--mode ask`` (`submission.md` S4): the scheduler asked about each
    submission -- its kind's ask on the very line the send would hand it --
    in place of the question; nothing is written or sent.  Past
    :data:`ASK_MAX_QUERIES` the rest are named, never dropped."""
    out: List[JobResult] = list(plan.skipped)
    for n, s in enumerate(plan.submissions):
        out += [JobResult(m.name, [], "takes", said=m.would())
                for m in s.members if m.follows]
        if n >= ASK_MAX_QUERIES:
            out.append(JobResult(s.name, [], "not asked"))
            continue
        out.append(dataclasses.replace(
            _ask(s.name, s.command, s.ask_in or s.cwd, kind=s.machine.kind,
                 domain=s.domain),
            request=s.request()))
    plan.record("asked", jobs=[{"job": r.name, "status": r.status,
                                **({"said": r.said} if r.said else {})}
                               for r in out])
    return out


@_acting("launch")
def send_launch(plan: LaunchPlan, *, said,
                shown: Optional[str] = None) -> List[JobResult]:
    """STEPS 4 and 5 of `job-system.md` § 6.0 -- the plan, sent as it was
    shown, and written down; nothing is decided here.

    ``said`` is the person's answer to the one question the verb put --
    every launch is asked, a run here as a submission is (`ask.Said`;
    ``--yes`` the answer given in advance).  The question is written down
    as what was asked, with its answer, a *no* too, and a *no* sends
    nothing; with nobody to ask (``said.asked`` false) nothing goes and the
    launch is refused, written down (`submission.md` S4).  Then
    the folder is checked against the one the plan was made from
    (:func:`_same_folder`) -- and, where the plan was shown by name
    (``shown``, :meth:`LaunchPlan.identity`: a page's Send), this plan is
    that one; the plan's writes are carried out -- every
    attempt opened and every script on disk before anything goes, so a
    scheduler's refusal costs one submission, never the scripts of those
    behind it -- and each submission goes out through ONE function
    (:func:`_go`), written down the moment it goes.  A shelf the scheduler
    refuses leaves the rest to go (``plan.tolerant``): its trials keep no
    launch record, so the next launch picks up exactly them.  Every refusal
    is written down."""
    # WHAT WAS ASKED, written as asked -- after the save when the launch
    # goes, so the state saved holds no line of it; with nothing saved, at
    # once.
    if not said.asked:
        why = ("not a terminal, so there is nobody to ask -- nothing was "
               "sent.  Pass --yes to go ahead with what is printed above "
               "without being asked.")
        plan.asked(said)
        plan.record("refused", reason=why)
        raise SubmitError(why)
    if not said:
        plan.asked(said)
        return []
    try:
        _same_folder(plan, shown)
    except SubmitError as exc:
        plan.asked(said)
        plan.record("refused", reason=str(exc))
        raise
    way_back = ("nothing was sent: launch it again once the folder can be "
                "written")
    if plan.save_before is not None:
        # A GROUP'S FIRST LAUNCH SAVES THE FOLDER'S STATE first -- the state
        # a redo of the group restores, every run it builds on in it
        # (`job-system.md` § 6.0, step 4; `checkpointing.md` § 9).  A state
        # that cannot be saved sends nothing.
        from .ledger import save_then_carry_out

        def save_refused(why: str) -> SubmitError:
            plan.asked(said)
            plan.record("refused", reason=why)
            return SubmitError(why)

        def asked_once_saved(kept) -> None:
            # THE STATE SAVED, said even when a write then stops (the
            # CLI prints it either way).
            plan.saved = kept.said()
            plan.asked(said)
        save_then_carry_out(
            plan.writes, plan.base, plan.save_before, engine=plan.engine,
            say=plan.record, refuse=save_refused, stopped=SubmitError,
            nothing="sent", asked=asked_once_saved,
            way_back=lambda k: f"nothing was sent; {k.way_back(plan.base)}")
    else:
        plan.asked(said)
        plan.writes.carry_out_or_say(plan.record, SubmitError,
                                     way_back=way_back)
    # THE OTHER WAY, ANSWERED: a run here goes as the person said --
    # waited on, or left in the background (`job-system.md` § 6.0).
    if said.other:
        plan.background = not plan.background
    # WHAT EACH STAGE TAKES, recorded where it lands (`job-system.md`
    # § 5.4): the run it continues from and the files that came across
    # (`continues`), a rung's gathered inputs (`gathers`), or nothing at a
    # first launch (`starts-cold`); a run of points' take-overs, of every
    # kind, its launch line's `walks` -- one shape.
    for s in plan.submissions:
        for m in s.members:
            if m.continuation is not None:
                # WHAT CAME ACROSS: a run's restart files -- files alone;
                # the points a run of points takes over are its `walks`.
                plan.record("continues", stage=m.name,
                            **m.continuation.ledger_facts(),
                            **({} if m.walk else {"copied": list(
                                m.carries or m.continuation.carries
                                or ())}),
                            written_as_ended=dict(m.warned))
            if m.took:
                # EACH INPUT WITH THE POINT IT IS FOR, in the point's one
                # wire form (`PointsOf`: every point answers `to_wire`),
                # none for a run's whole.
                plan.record("gathers", stage=m.name, inputs=[
                    {"file": t["file"], "from": str(t["from"]),
                     "point": (t["point"].to_wire()
                               if t["point"] is not None else None)}
                    for t in m.took])
            elif m.gathered:
                # LAUNCHED AGAIN, warm or cold, a rung that gathers still
                # carries the inputs its run was given, each from its run.
                plan.record("gathers", stage=m.name, carried=[
                    {**t, "from": str(t["from"])} for t in m.carried_gather])
            elif m.first and m.continuation is None:
                plan.record("starts-cold", stage=m.name, asked=m.cold)

    results: List[JobResult] = list(plan.skipped) + _consolidated(plan)
    refused: List[str] = []
    for s in plan.submissions:
        results += [JobResult(m.name, [], "takes", said=m.note())
                    for m in s.members if m.follows]
        try:
            results += _go(s, plan.record, background=plan.background,
                           inside=plan.inside)
        except SubmitError as exc:
            plan.record("refused", submission=s.name, reason=str(exc))
            if not plan.tolerant:
                raise
            refused.append(str(exc))
            results.append(JobResult(s.name, s.command, "scheduler refused",
                                     domain=s.domain, detail=str(exc)))
            results += [JobResult(m.name, [], "stays pending")
                        for m in s.members]
    if refused and len(refused) == len(plan.submissions):
        raise SubmitError("no shelf was accepted by the scheduler:\n"
                          + "\n".join(f"  {r}" for r in refused))
    return results


def _consolidated(plan: LaunchPlan) -> List[JobResult]:
    """EACH RUN THE LAUNCH FILLED, ITS PLUGINS RUN ONCE: the event ``filled``
    (`execution/monitor-plugins.md` § 2; `job-system.md` § 6.0, step 4),
    through the one entry (`materialize.consolidate`), once the plan is
    carried out and before the send -- not one of the plan's writes: it
    reads each run as the plan left it.  A failure is a line of its own
    (``unwritten``), its way on `jobset consolidate`; the send goes on, as
    at a point.  Nothing for a launch of no task's runs."""
    if plan.calc is None:
        return []
    from .commands import command
    from .materialize import consolidate
    done = consolidate(plan.calc, filled=[m.run_dir for s in plan.submissions
                                          for m in s.members])
    return [JobResult(c.stage, [], "unwritten", detail=c.failed, said=(
                "its result or its summary was not written; "
                + command("consolidate", base=plan.base,
                          flags=("--stage", c.stage))
                + " writes it"))
            for c in done if c.failed is not None]


def changed_since_prepared(calc, plan) -> List[str]:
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


def launch_footer(calc, plan: LaunchPlan, *, task: bool,
                  bound_s: Optional[int] = None,
                  grouped: bool = False) -> List[str]:
    """WHAT A LAUNCH SAYS UNDER ITS PLAN, before it asks (`job-system.md`
    § 6.0, step 2), and alone on a dry run: a member of a task changed since
    its prep (:func:`changed_since_prepared`), where each walk's or run
    here's output goes, and a grouped benchmark's per-trial bound
    (``bound_s``, ``grouped``)."""
    # WHERE A WALK'S OUTPUT GOES: each member's into the walk's log -- a
    # benchmark's trials, a group's stages, a sweep's points -- so the
    # terminal shows nothing while it runs (the unit 11 review)
    base = plan.base
    walks = ["  the walk's output: " + rel_to(base, s.log)
             for s in plan.submissions if s.direct and s.log]
    # WHERE A RUN HERE IS READ, in the background or not -- the question
    # may choose either: its own folder, the run script's session log
    # holding everything it prints, the engine's stdout its own output
    # (`runfiles.stdout_roles`).
    from ..runfiles import stdout_roles
    walks += ["  its output: " + rel_to(base, m.run_dir) + "/ -- the "
              f"{ROLE_SESSION_LOG} holds everything the run script prints, "
              f"the {stdout_roles(plan.engine)[0]} the engine's own"
              for s in plan.submissions if s.direct and not s.log
              for m in s.members]
    footer = walks + (["  per-trial bound: "
               + (f"{bound_s // 60} min" if bound_s else
                  "none -- each trial runs until it ends"
                  + ("" if plan.mode == "direct"
                     else ", or the job's time limit"))]
              if grouped else [])
    # A MEMBER CHANGED SINCE ITS PREP, SAID BEFORE IT RUNS (`job-system.md`,
    # *Changed since prepared*): the launch sends what prep wrote, and the
    # person reads first, in the words `status` says it, that this is not
    # the description as it stands now.
    if task:
        footer = changed_since_prepared(calc, plan) + footer
    return footer


def launch_shown(plan: LaunchPlan, footer=()) -> List[str]:
    """THE PLAN AS A LAUNCH SHOWS IT BEFORE IT ASKS (`job-system.md` § 6.0,
    step 2; `submission.md` S4): what it is about to do, then each
    submission's exact line -- by the code that sends it -- with its queue
    and every value of its header, what each member takes, and ``footer``
    (:func:`launch_footer`).  The terminal asks under it; the Jobs tab
    shows it with its Send."""
    from ..scheduler.emit import Directives
    here = plan.mode == "direct"
    lines = [("about to start here, in the background:" if plan.background
              else "about to run here, waited on:") if here
             else "about to submit:"]
    for r in plan.shown():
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
    return lines + list(footer)


def launch_results(results: List[JobResult], *, dry_run: bool = False,
                   background: bool = False) -> List[str]:
    """WHAT A LAUNCH SAYS IT SENT (`job-system.md` § 6.0) -- or, on a dry
    run, would: a line each, its first word what happened (``background``,
    a run here left to run), its command, and its job id or pid with how
    to stop it; then a partial submission, said loudly.  The terminal
    prints it; the Jobs tab's Send answers it."""
    from ..scheduler.emit import Directives
    verb = (("WOULD start in the background" if background
             else "WOULD run") if dry_run
            else "result")
    lines: List[str] = []
    for r in results:
        tail = (f"job {r.job_id}" + (f" -- {r.detail}" if r.detail else "")
                if r.job_id else
                (f"rc={r.returncode}"
                 + (f" -- {r.detail}" if r.detail else "")
                 if r.returncode is not None else
                 (r.detail or "") if r.status in ("started", "submitted",
                                                  "unwritten")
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
             # A RUN WHOSE RESULT LAUNCH COULD NOT WRITE, and the send went.
             else "UNWRITTEN" if r.status == "unwritten"
             else "UNREAD   " if r.status == "unread"
             else verb)
        lines.append(f"  {v}  {r.name:<12} {' '.join(r.command)}  "
                     f"[{r.shown}] {tail}".rstrip())
        if r.request:
            lines.append(f"  {'':9}  {Directives.said(r.request)}")
    # A PARTIAL SUBMISSION SAYS SO, LOUDLY.  One shelf refused by the
    # scheduler does not cancel the others, so the run can end with some
    # jobs queued and some not; the refused shelves' trials stay pending,
    # so re-running `launch` picks up exactly them.
    refused = [r for r in results if r.status == "scheduler refused"]
    if refused:
        lines += ["", f"  {len(refused)} group(s) the scheduler refused -- "
                      f"their trials stay pending, the rest are queued:"]
        for r in refused:
            lines.append(f"    {r.name}")
            lines += [f"      {ln}" for ln in (r.detail or "").splitlines()]
        lines.append("  Re-run this launch after fixing the ask; the groups "
                     "already queued are skipped.")
    return lines


#: R-L22's words, and its way on (`job-system.md` § 6.0, step 4).
_FOLDER_CHANGED = "the folder changed since this launch was planned"
_SEE_THE_NEW_PLAN = "Nothing was sent.  Launch again to see the new plan."


def _same_folder(plan: LaunchPlan, shown: Optional[str] = None) -> None:
    """The folder is the one the plan was made from (`job-system.md` § 6.0,
    step 4): the plan made again from it now, and compared with the one
    shown, line by line (:meth:`LaunchPlan.made_from`) -- a member launched,
    a run ended or a file changed since is refused, saying to launch again
    to see the new plan.  A plan shown by name -- ``shown``, from the Jobs
    tab, the plan made at Send compared with it -- that is not this one is
    refused alike (R-L22).  Nothing is written before this passes."""
    if shown is not None and shown != plan.identity():
        raise SubmitError(
            f"{_FOLDER_CHANGED}: the plan made now is not the plan "
            f"shown.\n  {_SEE_THE_NEW_PLAN}")
    if plan.remake is None:
        return
    try:
        now = plan.remake()
    except SubmitError as exc:
        raise SubmitError(
            f"{_FOLDER_CHANGED}, and launched now it is refused:\n  {exc}\n"
            f"  {_SEE_THE_NEW_PLAN}") from None
    was, got = plan.made_from(), now.made_from()
    if was == got:
        return
    from itertools import zip_longest
    a, b = next((x, y) for x, y in zip_longest(was, got) if x != y)
    raise SubmitError(
        f"{_FOLDER_CHANGED}:\n"
        f"  planned: {a or '(nothing)'}\n"
        f"  now:     {b or '(nothing)'}\n"
        f"  {_SEE_THE_NEW_PLAN}")


def _to_stop_it(line: str) -> str:
    """HOW TO STOP A JOB A LAUNCH LEAVES GOING, said on its line -- a run
    left in the background and a queue job alike (`job-system.md` § 6.0a):
    ``line``, the command that stops it."""
    return f"to stop it: {line}"


def _go(s: Submission, record, *, background: bool = False,
        inside: Optional[Inside] = None) -> List[JobResult]:
    """THE ONE SENDER (`job-system.md` § 6.0, step 4) -- a stage, a shelf,
    a chain, here or to the scheduler: the line run where the plan said,
    each member's launch recorded by the one writer (:func:`_record_launch`),
    and the ledger told the moment it goes -- a run here when it STARTS, a
    scheduler job when it is given its id.  ``background``: a run here is
    started and left -- its own session, so closing the terminal does not
    end it, and nothing attached to it, because everything its scripts print
    already goes to their own files (the run script's runwrap log, a walk's
    log) -- and the send does not wait.  A SEQUENCE OF GROUPS (``s.sequence``,
    `job-system.md` § 6.0) has no member of its own: its address names its
    groups, and its launch record gets the job's id once the scheduler
    gives it.  A group's launch ``inside`` a sequence's job records each run
    as that job's and adds its runs to that job's address, writing none of
    its own."""
    env = {**os.environ, LAUNCH_CLAIM_VAR: LAUNCH_CLAIM}
    # A RUN HERE WITH A WALL ON ITS CARD is told it the same way a sent job
    # is (`running-a-job.md` § 3.6); one stating none runs until done.
    if (s.direct and s.sent is not None and s.sent.time
            and _own_walls("direct", inside)):
        from ..runtime_info import WALL_VAR
        from ..scheduler.quantities import parse_walltime
        env[WALL_VAR] = str(parse_walltime(s.sent.time))
    names = [m.name for m in s.members]
    if s.direct:
        # The launch-door claim rides the child ENV here: inheritance
        # survives forks and backgrounding, so a detached local run
        # launched through this verb passes its gate.
        detached = (dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
                    if background else {})
        try:
            proc = subprocess.Popen(s.command, cwd=str(s.cwd), env=env,
                                    **detached)
        except OSError as exc:
            raise SubmitError(
                f"{s.name}: could not run {s.command[0]!r} ({exc})") from None
        # AT START, after the process exists: run.json answers "was this
        # launched?", and a record written on completion would leave a running
        # attempt reading as never launched for its whole runtime.  A failed
        # START records nothing -- Popen raising means no process exists.
        for m in s.members:
            _record_launch(m, mode="direct", command=s.command,
                           inside=inside)
        unsent = _stamped(s, None)
        from .. import joblist
        if inside is not None:
            # RIDES A SEQUENCE'S JOB: its runs added to that job's address
            # -- the job's to keep and to forget, never this launch's.
            job, unkept = None, _ride(inside, s)
        else:
            job, unkept = _keep(joblist.run_here(
                pid=proc.pid, background=background,
                calculation=_calculation_of(s), members=_job_members(s),
                sequence=_sequence_address(s)))
        record("launched", submission=s.name, command=s.command,
               members=names, **_member_facts(s),
               **({"job": job.id} if job is not None and unkept is None
                  else {}),
               **({"not_on_address": unkept} if unkept else {}),
               **({"record_unwritten": unsent} if unsent else {}),
               **({"sequence": [g["number"] for g in s.sequence["groups"]]}
                  if s.sequence else {}),
               **({"background": True, "pid": proc.pid} if background
                  else {}))
        if background:
            # HOW TO STOP IT, said with it: `molbuilder jobs stop`, which
            # signals the run's process group -- a signal to the run script
            # alone would wait for the engine to end, bash running a trap
            # only after the command it waits on (`job-system.md` § 6.0,
            # § 6.0a).
            return ([JobResult(s.name, s.command, "started",
                               said="started in the background",
                               detail=f"pid {proc.pid}; " + _to_stop_it(
                                   jobs_as_typed("stop", job.id)
                                   if unkept is None else
                                   f"kill -- -{proc.pid} ({unkept})"),
                               address=job if unkept is None else None)]
                    + ([JobResult(m.name, [], "rides", said=s.rides)
                        for m in s.members] if s.rides else []))
        try:
            rc = proc.wait()
        except BaseException:
            # STOPPED AT ITS TERMINAL: the run script got the stop too, and
            # its trap is still closing; once it has ended, each run is read
            # once through the run door while its address is on file -- a
            # process gone with no marker written is its run's end, written
            # once (`runs.concluded`) -- and its address done with.  One not
            # ended by then keeps its address, for `jobs status` to ask
            # (`job-system.md` § 6.0a).  A launch inside a sequence's job
            # wrote none.
            if job is not None and _ended_within(proc):
                _read_once(job)
                joblist.forget(job)
            raise
        # IT RAN HERE AND ENDED -- how it ended is the status door's, read
        # by the launch verb once every submission has gone, which then
        # removes its address (`_cli`, `job-system.md`, *A run here, waited
        # on*).
        return ([JobResult(s.name, s.command, "ran", returncode=rc,
                           detail="; ".join(w for w in (unkept, unsent)
                                            if w) or None,
                           address=job if unkept is None else None)]
                + ([JobResult(m.name, [], "rides", said=s.rides)
                    for m in s.members] if s.rides else []))
    try:
        cp = subprocess.run(s.command, cwd=str(s.cwd), capture_output=True,
                            text=True, env=env)
    except OSError as exc:
        raise SubmitError(
            f"{s.name}: could not run {s.command[0]!r} ({exc})") from None
    kind = s.machine.kind
    if cp.returncode != 0:
        raise SubmitError(
            f"{kind.what} refused {s.name} (rc={cp.returncode}):\n"
            f"{cp.stderr.strip()}" + s.refusal_hint)
    # THE SCHEDULER TOOK IT (rc 0): the job is queued whatever its words
    # say, so the launch is recorded -- an id it did not print is recorded
    # unknown, and said, so the next launch never empties a run a queued
    # job is in.
    try:
        jid, unread = _job_id_of(kind, cp.stdout), None
    except SubmitError as exc:
        jid, unread = None, (f"{exc} -- the job is queued; the scheduler's "
                             f"own list of your jobs names it")
    for m in s.members:
        # INTO ITS RUN, never the container: the run's `run.json` is what
        # `materialize.newest_launched` reads (`project-layout.md` § 1.6.3).
        _record_launch(m, mode="submit", command=s.command, job_id=jid,
                       placement=s.placement, sent=s.sent,
                       scheduler=s.scheduler_said(jid, m.run_dir))
    unsent = _stamped(s, jid)
    kept = {}
    unkept = None
    if jid is not None:
        from .. import joblist
        from ..scheduler.queue import cluster
        job, unkept = _keep(joblist.queue_job(
            job_id=jid, cluster=cluster(s.machine.scheduler),
            calculation=_calculation_of(s),
            members=_job_members(s), sequence=_sequence_address(s)))
        kept = {"job": job.id} if unkept is None else {}
    record("launched", submission=s.name, command=s.command, job_id=jid,
           domain=s.domain, members=names, **_member_facts(s), **kept,
           **({"not_on_address": unkept} if unkept else {}),
           **({"sequence": [g["number"] for g in s.sequence["groups"]]}
              if s.sequence else {}),
           **({"record_unwritten": unsent} if unsent else {}))
    # HOW TO STOP IT, said with it, as a run left in the background says it
    # (`job-system.md` § 6.0a): its address on file, `molbuilder jobs stop`.
    stop = _to_stop_it(jobs_as_typed("stop", job.id)) if kept else None
    return ([JobResult(s.name, s.command, "submitted", job_id=jid,
                       domain=s.domain,
                       detail="; ".join(w for w in (stop, unread, unkept,
                                                    unsent) if w) or None,
                       address=job if kept else None)]
            + ([JobResult(m.name, [], "rides", said=s.rides, job_id=jid)
                for m in s.members] if s.rides else []))


def _stamped(s: "Submission", job_id: Optional[str]) -> Optional[str]:
    """A sequence's launch record stamped as its job went
    (`sequence.sent`) -- ``None``, or why it could not be, said on the
    launch's line and in the ledger: the job went all the same, and its
    runs read the record's facts, written before it went."""
    if not s.sequence:
        return None
    from .sequence import SequenceError, sent
    try:
        sent(s.sequence["record"], job_id=job_id)
    except (SequenceError, OSError) as exc:
        return ("its launch record was not stamped with when it went"
                + (f" and job {job_id}" if job_id else "") + f" ({exc})")
    return None


def _calculation_of(s: "Submission") -> Path:
    """The calculation a submission's job belongs to -- its members', or,
    for a sequence of groups, which has none, the folder its walk runs
    from: the calculation's own."""
    return s.members[0].base if s.members else Path(s.cwd)


def _sequence_address(s: "Submission") -> Optional[dict]:
    """What a sequence's job address says of it (`joblist.Job.sequence`):
    its name and groups; ``None`` for every other submission."""
    if not s.sequence:
        return None
    return {"name": s.sequence["name"], "groups": [
        {"number": g["number"], "stages": list(g["stages"])}
        for g in s.sequence["groups"]]}


def _ride(inside: Inside, s: "Submission") -> Optional[str]:
    """A group's launch inside a sequence's job: its runs added to that
    job's address (`joblist.add_members`) -- ``None``, or why they could
    not be, said on the launch's line: the job's runs record it all the
    same, and are read by their own records."""
    from .. import joblist
    try:
        joblist.add_members(inside.job, _job_members(s))
    except (joblist.JobFileError, OSError) as exc:
        return f"its runs are not on job {inside.job}'s address ({exc})"
    return None


def _job_members(s: "Submission") -> Dict[str, Dict[str, str]]:
    """Each member's run as a job's address names it (`joblist.Job`): as a
    record names a run (`runrecord.RunRef`), its folder -- whose launch
    record its state is asked through (`job-system.md` § 6.0a)."""
    from ..runrecord import RunRef
    return {m.name: {"run": str(RunRef.at(m.base, m.run_dir))}
            for m in s.members}


def _ended_within(proc) -> bool:
    """Whether a run here a launch was stopped over has ended within twice
    the time its exit trap gives its monitor (`runwrap.MONITOR_STOP_S`) --
    the trap's own close, with room.  A second stop at the terminal ends
    the wait: it is not taken as an end."""
    from ..runwrap import MONITOR_STOP_S
    try:
        proc.wait(timeout=2 * MONITOR_STOP_S)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        return False
    return True


def _read_once(job) -> None:
    """The job's runs read once by the status door's answer for a job
    (`runstatus.job_members`, what `molbuilder jobs status` reads before it
    removes an address) -- a run here whose process went with no marker
    written has its end written then (`runs.concluded`) -- for a launch
    stopped at its terminal, before its address goes.  Its file is read
    again first: a sequence's groups added their runs to it as they went.
    Read for what it writes alone, and nothing it meets is raised over the
    stop."""
    from .. import joblist
    from .runstatus import job_members
    try:
        job_members(joblist.find(job.id) or job)
    except Exception:                       # noqa: BLE001 -- the stop is
        pass                                # what is said


def _keep(job):
    """``(job, None)`` -- the job's address written (`joblist.write`,
    `job-system.md` § 6.0a) -- or ``(job, why)`` when it could not be: the
    job has gone out already, so the send goes on, and its line says
    why."""
    from .. import joblist
    try:
        joblist.write(job)
    except OSError as exc:
        return job, (f"its address could not be kept, so "
                     f"`{JOBS_PROG}` will not list it: {exc}")
    return job, None


def _plan_shelves(jobset: JobSet, base: Path, *, machine, mode: str,
                  side: Optional[str], time_s: Optional[int],
                  trial_timeout_s: Optional[int], told) -> LaunchPlan:
    """ONE scheduler job per RESOURCE SHELF of the sweep
    (`generator.md` § 4.3a).

    The standing rule -- *a scheduler is handed few, deliberate jobs* --
    is kept by construction: each shelf IS one job, and the value axes
    keep the shelf count small.  What the grouping replaces is one
    job PER TRIAL, which made an N-point sweep cost N queue waits; on an HPC
    a submission is expensive and unpredictable, and a benchmark's output is
    timing data, not the structure, so the trials ride one allocation in
    sequence.

    **The shelves are prep's** (`shelves.shelves_of`, the one partition):
    by each trial's GPU request, then by its exact ask, each named in full,
    ``bench-group-<side>-<cell>`` -- so the CPU shelf asks no GPU and
    devices are never held while CPU trials run -- each side's widest first,
    and each with the one header prep wrote and placed on the benchmark's
    one queue.  ``side`` (``"cpu"``/``"gpu"``) sends one side, the other
    staying pending for a later `launch bench`.

    The per-shelf pieces (:func:`_plan_shelf`): the walk of its trials still
    to run, planned here and written by the send, and every included trial's
    launch record, stamped with the ONE job id, so `status` and a later
    single-trial re-run see the truth.  ``ask`` asks the scheduler about
    each shelf -- the jobs the send would hand it.
    """
    from .shelves import ShelfError, shelves_of, sides_of
    try:
        sides = sides_of(jobset.jobs)
        shelves = shelves_of(jobset.jobs)
    except ShelfError as exc:
        # NOT SHELVED AS ITS PREP SHELVED THEM (R-L43): its way back.
        raise SubmitError(f"{exc}  "
                          + rollback("the benchmark's prep", base=base)
                          ) from None
    if side and not sides[side]:
        raise SubmitError(
            f"this sweep has no {side} trials to submit.  next:\n    "
            + _read_back(base / job_dir_names(jobset)[jobset.jobs[0].name],
                         base))
    plan = LaunchPlan(base, mode, [], tolerant=True)
    # THE TRIALS STILL TO RUN, the one answer the walk here reads too
    # (:func:`_bench_trials`) -- of the sides this launch sends, in the
    # sweep's order.
    sent = {j.name for this in ("cpu", "gpu")
            if not (side and this != side) for j in sides[this]}
    trials = {m.job.name: m for m in _bench_trials(
        jobset, base, plan, mode=mode,
        jobs=[j for j in jobset.jobs if j.name in sent])}
    for this, names, members in shelves:
        pending = [trials[j.name] for j in members if j.name in trials]
        if not pending:
            continue            # already rode a group, or a side not sent
        _plan_shelf(jobset, base, pending, names, members, plan,
                    trial_timeout_s=trial_timeout_s, told=told,
                    time_s=time_s, machine=machine)

    if not plan.submissions:
        raise _all_launched(jobset, base, side=side,
                            count=len(sides[side]) if side
                            else len(jobset.jobs))
    return plan


def _one_container(pending: List["_Member"], base: Path) -> Path:
    """The one folder every trial of a benchmark's walk lies in -- its bench
    container, the trial's parent and not its attempt's (`project-layout.md`
    § 1.5a) -- from which a walk runs, here or on a queue (R-L43)."""
    containers = {m.container.parent for m in pending}
    if len(containers) != 1:
        raise SubmitError(
            "the sweep's trials do not share one container -- a walk of "
            f"them needs the one parent that sees them all; found "
            f"{sorted(str(c) for c in containers)}.  "
            + rollback("the benchmark's prep", base=base))
    return next(iter(containers))


def _all_launched(jobset: JobSet, base: Path, *, count: int,
                  side: Optional[str] = None) -> SubmitError:
    """The refusal of a benchmark's walk with nothing left to run, and the
    next step: reading what its trials measured (R-L40)."""
    return SubmitError(
        f"all {count} {side + ' ' if side else ''}trials are launched.  "
        f"next:\n    "
        + _read_back(base / job_dir_names(jobset)[jobset.jobs[0].name],
                     base))


def _empty_scratch_fn(when: str, head: str) -> List[str]:
    """THE RUN'S SCRATCH FOLDER, EMPTIED (`engines/transport.md` § 2a.11,
    *What a run's points share*): the walk's ``empty_scratch`` -- the files
    the one answer names an engine's scratch (`warmfiles.scratch_families`,
    each family a glob of the shell's) and nothing else, and what went,
    with its size in du's words, to the log, each line under the walk's
    ``head``."""
    import shlex as _sh
    from ..warmfiles import scratch_families
    globs = " ".join("*" + _sh.quote(f[1:]) for f in scratch_families())
    return [
        "empty_scratch() {",
        '    _d="$1"',
        '    if [ ! -d "${_d}" ]; then',
        f'        echo "{head} {when} $(basename "${{_d}}")/ not there -- '
        f'nothing emptied" >> "$LOG"; return 0',
        "    fi",
        f'    _gone=$(cd "${{_d}}" && ls -d -- {globs} 2>/dev/null '
        f'| tr "\\n" " ")',
        '    if [ -n "${_gone}" ]; then',
        f'        _size=$(cd "${{_d}}" && du -ch -- {globs} 2>/dev/null '
        f'| tail -1 | cut -f1)',
        f'        (cd "${{_d}}" && rm -f -- {globs})',
        f'        echo "{head} {when} $(basename "${{_d}}")/ emptied -- '
        f'${{_gone}}(${{_size}})" >> "$LOG"',
        "    else",
        f'        echo "{head} {when} $(basename "${{_d}}")/ empty" >> "$LOG"',
        "    fi",
        "}",
    ]


class WalkCommand(str):
    """A walk step's command as shell words, run as they stand -- a group's
    launch in a sequence of groups (`job-system.md` § 6.0); every other
    step names a run script, which the walk runs with ``bash``."""


@dataclass(frozen=True)
class WalkLoop:
    """A walk step over the planned points below a container of the run,
    which its job plans (`execution/runs-of-points.md` § 1.2, *the loop
    step*), BY ITS KIND'S PICK (*The kind's pick*): before each point
    ``pick``, the pick script, run in the container ``home``; ``next``, the
    file there naming the point it picked -- run, its run script ``run_sh``
    with ``args``, as a member named ``<member>@<folder>`` -- nothing ending
    the loop; then ``finish``, the run's end, run in ``home`` once (rule
    6).  ``skip``, the folders this launch took over, said passed over;
    ``before``, the files copied into each folder just before it runs (the
    call's seed), from the folder the walk runs in.  One call failing stops
    no other."""
    run_sh: str
    args: str
    home: str
    pick: str
    next: str
    finish: str
    skip: Tuple[str, ...] = ()
    before: Tuple[str, ...] = ()


def _walk_script(name: str, steps, *, where: str, log: str,
                 member_word: str = "trial",
                 bound_s: Optional[int] = None,
                 needs: Optional[Sequence] = None,
                 empties: Optional[Dict[int, str]] = None,
                 empty_at_end: Optional[str] = None,
                 walls: Optional[Sequence[Optional[int]]] = None,
                 one_start: bool = False, enters: str = "",
                 tag: str = "group", started: Sequence[str] = (),
                 again: str = "") -> str:
    """THE ONE WALK SCRIPT -- what runs several members one after another in
    one submission: a benchmark's trials (a shelf sent to a queue, or its
    unlaunched trials run here, `generator.md` § 4.3a), a group's stages
    (`project-layout.md` § 1.6.6), a swept rung's points
    (`execution/runs-of-points.md` § 1.2, *the walk*), a sequence's groups
    (`job-system.md` § 6.0).  ``steps`` are ``(name, folder, run script,
    its arguments, before)``: the folder from where the walk runs -- the
    run script run with ``bash``, a :class:`WalkCommand`, shell words run
    as they stand (a group's launch), or a :class:`WalkLoop`, a container's
    points as its kind's pick names them -- and ``before`` the files copied
    into it just before it starts -- ``(source, folder)`` pairs, a sweep's
    start (its `along` row), a call's seed; ``()`` for every other walk.
    ``bound_s`` is a per-member bound, a member past it killed, and it
    reads *failed* (a benchmark's, `generator.md` § 4.3a).  A member that
    fails leaves the rest to run, and the walk exits nonzero when any
    failed -- unless ``needs`` names, for each step, the steps it builds
    on -- an index, a tuple of them, or ``None`` for none (a device point's
    start, the point before it in its frame, `engines/transport.md` § 2a.9; a
    vibration's force constants its relaxation,
    `engines/vibration-siesta-run.md` § 5): a step whose need failed, or was
    not run, is not run, and the walk goes on with the rest.  Stopped by the
    person (Ctrl-C at a launch waited on, a lost terminal, ``molbuilder jobs
    stop`` of one left in the background, a cancel), it starts no further
    member.  What the scheduler tells the job it reads in molbuilder's names,
    which the job's header says once for everything it starts
    (`kinds.Kind.job_lines`).  ``one_start``: the members share ONE WALL -- a
    run of points whose record says so (the kind table's ``wall``, a
    vibration's calls) -- and THE RUN'S START the walk states once itself for a
    run here (``MB_JOB_STARTED``, `running-a-job.md` § 3.6), so every member
    counts the one wall; every other walk's members count from their own
    starts.  ``empties`` names, by the index of the step it stands before, a
    folder whose scratch family the walk empties there -- a device run's
    ``tsgf/`` as each round begins -- and ``empty_at_end`` the folder emptied
    after the last step, a failed member's included; both from the folder the
    walk runs in (`engines/transport.md` § 2a.11).  Stopped by the person, the
    walk starts no further member and empties nothing more.  ``walls`` are a
    walk run here's: each member's wall in seconds, told to it as a sent job's
    is (``MB_WALL_S``, `running-a-job.md` § 3.6) -- its own card's, ``None``
    for one stating none; on a queue the job's line tells every member the
    job's wall, from the job's start.  ``enters``: the environment the walk's
    own steps run in, entered before the first -- a sequence's, whose steps run
    molbuilder: molbuilder's own, by the one bootstrap every script uses
    (`runwrap.env_bootstrap`).  ``tag`` heads every line of its log,
    ``[<tag>]`` -- ``walk`` for a run of points' walk, whose members are its
    points, not a group's stages.  ``started``: the session logs of the points
    a run of points' walk runs, and the next-point file of each picking
    container (its first pick is the walk begun, `runs-of-points.md` § 1.2,
    rule 3), each by its path from the folder the walk runs in: **the walk
    starts once**, as every run does (`project-layout.md` § 1.6.1), so a walk
    that finds any of them refuses before it starts a point -- a job its
    scheduler requeued ends so, without running -- naming ``again``, the launch
    that opens the next run (`execution/runs-of-points.md` § 3).  THE TWO-LAYER
    MODEL HOLDS (`scheduler.md` § 6a): this file orders, copies the starts and
    bounds; each member's own ``.run.sh`` activates its environment and
    launches its engine, exactly as when it runs alone."""
    from ..identity import holds_a_start
    from ..runwrap import shell_literal
    from ..runtime_info import JOB_STARTED_VAR
    when = "$(date '+%Y-%m-%dT%H:%M:%S')"
    head = f"[{tag}]"
    lines = [
        "#!/usr/bin/env bash",
        f"# {GroupNames(name).run_script} -- {where}, in sequence",
        "# (job-system.md § 6.0).  Regenerated at each launch.  THE TWO-LAYER",
        "# MODEL HOLDS (scheduler.md § 6a): this file is the launcher layer",
        "# only -- ordering, starts and bounds.  Env activation and the",
        f"# engine launch stay in each member's own {ROLE_RUN_SCRIPT}, "
        "exactly as when",
        "# it runs alone.  A walk whose own steps run molbuilder enters",
        "# molbuilder's environment by the same bootstrap (runwrap.env_bootstrap).",
        "set -u",
        # THE RUN'S START, once for every member, where the members share
        # one wall (running-a-job.md § 3.6): a job's header said it; run
        # here, the walk says it now.
        *([f': "${{{JOB_STARTED_VAR}:=$(date +%s)}}"',
           f"export {JOB_STARTED_VAR}"]
          if one_start else []),
        f'LOG="{log}"',
        # EVERYTHING IT SAYS IS IN ITS LOG -- bash's own errors and a start
        # that could not be copied among them -- so a walk left in the
        # background loses nothing (`job-system.md` § 6.0).
        'exec 2>> "$LOG"',
        # THE WALK STARTS ONCE: a point it runs already holds a start.
        *([f"for _s in {' '.join(started)}; do",
           '    if [ -e "$_s" ]; then',
           # The sentence a literal -- it names a launch as a person
           # types it (`identity.as_typed`) -- the point's file and the
           # time spliced in live.
           "        echo " + shell_literal(
               f"{head} \0W\0 refused -- {holds_a_start(chr(0) + 'S' + chr(0), again)}",
               {"\0W\0": when, "\0S\0": "$_s"}) + ' >> "$LOG"',
           "        exit 2",
           "    fi",
           "done"] if started else []),
        f'echo "{head} {when} start {member_word}s={len(steps)} per-{member_word}-bound='
        f'{f"{bound_s}s" if bound_s else "none"} '
        f'job=${{{JOB_ID}:-none}} node=$(hostname) '
        f'alloc_ntasks=${{{NTASKS}:-unset}} '
        f'alloc_cpus=${{{CPUS_PER_TASK}:-unset}}" >> "$LOG"',
        # THE WALK'S OWN ENVIRONMENT, where its steps run molbuilder (a
        # sequence's): entered here, once, before the first step.
        *([enters] if enters else []),
        "fails=0",
        # EACH STEP'S FLAG, where a step builds on another: 1 once it ran
        # and succeeded, 0 when it failed or was not run.
        *([f"_ok_{k}=0" for k in range(len(steps))]
          if needs is not None else []),
        # STOPPED BY THE PERSON -- Ctrl-C, a lost terminal, a cancel --
        # the walk starts no further member (bash runs this after the
        # running member returns; one under a per-member bound ends at it).
        f'_walk_stopped() {{ echo "{head} {when} stopped -- no further '
        f'{member_word}" >> "$LOG"; exit 130; }}',
        "trap _walk_stopped INT TERM HUP",
        *(_empty_scratch_fn(when, head) if empties or empty_at_end else []),
        "run_member() {",
        '    _name="$1"; _dir="$2"; shift 2',
        "    _t0=$(date +%s)",
        f'    echo "{head} {when} -> ${{_name}} starts" >> "$LOG"',
        (f'    ( cd "${{_dir}}" && timeout -k 30 {bound_s} '
         '"$@" ) >> "$LOG" 2>&1'
         if bound_s else
         '    ( cd "${_dir}" && "$@" ) >> "$LOG" 2>&1'),
        "    _rc=$?",
        '    if [ "${_rc}" -eq 124 ]; then',
        (f'        echo "{head} ${{_name}} hit the {bound_s}s '
         f'per-{member_word} bound -- killed; it reads failed" >> "$LOG"'
         if bound_s else
         f'        echo "{head} ${{_name}} killed (124)" >> "$LOG"'),
        "    fi",
        '    if [ "${_rc}" -ne 0 ]; then fails=$((fails+1)); fi',
        "    _t1=$(date +%s)",
        f'    echo "{head} {when} <- ${{_name}} finished rc=${{_rc}} '
        'took=$(( _t1 - _t0 ))s" >> "$LOG"',
        "    return ${_rc}",
        "}",
    ]
    import shlex as _shlex
    from ..runtime_info import WALL_VAR
    for k, (member, folder, run_sh, args, before) in enumerate(steps):
        if empties and k in empties:
            lines.append(f'empty_scratch {_shlex.quote(empties[k])}')
        wall = walls[k] if walls else None
        told = f"{WALL_VAR}={int(wall)} " if wall else ""
        # WHAT ITS FAILURE DOES: with ``needs``, its flag stays 0 and the
        # steps that build on it are not run; else nothing, the rest run.
        # THE POINT WORDS FROM THEIR HOME (`runpoints`; `execution/
        # runs-of-points.md` § 6), as every reader of the walk says them.
        failed = (f' || {{ echo "{head} {when} {member} {FAILED} -- what '
                  f'builds on it is {NOT_RUN}" >> "$LOG"; }}'
                  if needs is not None else " || true")
        if isinstance(run_sh, WalkLoop):
            # THE LOOP STEP: the points its kind's pick names, each its own
            # member; the ones taken over said passed; each seeded just
            # before it runs; one failing stops no other.
            copies = " && ".join(f'cp -f {_shlex.quote(src)} "$_d"/'
                                 for src in run_sh.before)
            # THE KIND'S PICK (`runs-of-points.md` § 1.2, *The kind's
            # pick*): before each point the pick script, in the
            # container, names the point to run next in its next-point
            # file; nothing ends the loop -- no name order, no fallback --
            # and so does a pick that fails.  The shell reads one name
            # and decides nothing.  Then the run's end, in the container,
            # once (rule 6).
            hq = _shlex.quote(run_sh.home)
            nq = _shlex.quote(run_sh.next)
            skip = " ".join(run_sh.skip)
            run = ([f'for _n in {skip}; do echo "{head} {when} '
                    f'{member}@$_n {TAKEN_OVER} -- {NOT_RUN}" >> "$LOG"; '
                    f'done'] if run_sh.skip else [])
            run += [
                "while :; do",
                f'    if ! ( cd {hq} && bash {_shlex.quote(run_sh.pick)} '
                f') >> "$LOG" 2>&1; then',
                f'        echo "{head} {when} {member}: the pick failed" '
                f'>> "$LOG"',
                "        fails=$((fails+1)); break",
                "    fi",
                '    _want=""',
                f'    if [ -f {nq} ]; then IFS= read -r _want < {nq} '
                f'|| true; fi',
                '    case "${_want}" in */*|.*) _want="" ;; esac',
                '    [ -n "${_want}" ] || break',
                f'    _d={hq}/"${{_want}}"/',
                '    if [ ! -d "${_d}" ]; then',
                f'        echo "{head} {when} {member}: the pick named '
                f'${{_want}}, no folder of {run_sh.home}" >> "$LOG"',
                "        fails=$((fails+1)); break",
                "    fi",
                '    _n="${_want}"']
            if copies:
                run.append(
                    f'    if ! {copies}; then echo "{head} {when} '
                    f'{member}@$_n {NOT_RUN} -- its start could not be '
                    f'copied" >> "$LOG"; fails=$((fails+1)); continue; '
                    f'fi')
            run += [f'    {told}run_member "{member}@$_n" "$_d" '
                    f'bash "{run_sh.run_sh}"'
                    + (f" {run_sh.args}" if run_sh.args else "")
                    + " || true",
                    "done",
                    f'( cd {hq} && bash {_shlex.quote(run_sh.finish)} ) '
                    f'>> "$LOG" 2>&1 || fails=$((fails+1))']
            if needs is not None:
                run.append(f"_ok_{k}=1")
        else:
            what = (str(run_sh) if isinstance(run_sh, WalkCommand)
                    else f'bash "{run_sh}"')
            call = (f'{told}run_member "{member}" "{folder}" {what}'
                    + (f" {args}" if args else "")
                    + (f" && _ok_{k}=1" if needs is not None else "")
                    + failed)
            run = [call]
            if before:
                # ITS START, copied just before it runs (`along`): from a
                # point done before it, which may be one this very walk
                # finished -- or it is not run, since its record names that
                # start (`.continued-from`, written with the plan).
                copies = " && ".join(f"cp -f {_shlex.quote(src)} "
                                     f"{_shlex.quote(dst)}/"
                                     for src, dst in before)
                run = ([f"if {copies}; then"]
                       + [f'    echo "{head} {member}: starts from {src}" '
                          f'>> "$LOG"' for src, _dst in before]
                       + [f"    {call}",
                          "else",
                          f'    echo "{head} {when} {member} {NOT_RUN} -- its '
                          f'start could not be copied" >> "$LOG"',
                          "    fails=$((fails+1))",
                          "fi"])
        need = needs[k] if needs is not None else None
        on = (() if need is None else (need,) if isinstance(need, int)
              else tuple(need))
        if not on:
            lines += run
            continue
        # IT BUILDS ON OTHER STEPS: run once each ran and succeeded.
        lines += [f"if {' && '.join(f'[ "${{_ok_{n}}}" -eq 1 ]' for n in on)}; then",
                  *[f"    {r}" for r in run],
                  "else",
                  f'    echo "{head} {when} {member} {NOT_RUN} -- what it '
                  f'builds on {FAILED} or did not run" >> "$LOG"',
                  "fi"]
    if empty_at_end:
        lines.append(f"empty_scratch {_shlex.quote(empty_at_end)}")
    lines += [f'echo "{head} {when} done fails=${{fails}}" >> "$LOG"',
              "exit $(( fails > 0 ))", ""]
    return "\n".join(lines)


def _bench_trials(jobset: JobSet, base: Path, plan: LaunchPlan, *,
                  mode: str, jobs=None) -> List[_Member]:
    """A benchmark's walk: its trials still to run -- of ``jobs``, all of
    them by default -- each through the trial's planner
    (:func:`_plan_trial`: where it runs, and whether it was launched) and
    its gate: it starts cold.  The walk here and a queue's shelves both
    send this answer; a trial launched before is passed over by name
    (``plan.skipped``)."""
    pending: List[_Member] = []
    for job in (jobset.jobs if jobs is None else jobs):
        m = _plan_trial(jobset, base, job, mode=mode)
        if isinstance(m, JobResult):
            plan.skipped.append(m)          # measured before
            continue
        # THE GATES GUARD EVERY DOOR (review 2026-08-21): a trial refused
        # when sent by name must not go silently by riding a walk.  And the
        # COLD gate (user, same day: "it is the submission that determines
        # the actual state of the run"): the pin baked the intent at prep;
        # here the deck itself is verified -- where it IS, the trial's
        # attempt (`project-layout.md` § 1.5a).
        try:
            check_trial_starts_cold(m.read_from, job,
                                    engine=jobset.engine)
        except TrialNotCold as e:
            raise SubmitError(str(e)) from e
        run_name = m.names.run_script
        plan.reads += [_as_found(m.read_from / f, base)
                       for f in (job.script, run_name)]
        pending.append(m)
    return pending


def _walk_of(members: List[_Member], container: Path) -> list:
    """Each member as the walk runs it -- its name, the folder it runs in
    from the walk's own (its run: `project-layout.md` § 1.5a), its run
    script, and its own counts, the shield against what an allocation
    tells each run; no start to copy.  One answer for a benchmark's walk
    here, a queue's shelf and a group."""
    return [(m.name, str(m.run_dir.relative_to(container)),
             m.names.run_script,
             " ".join(_counts_of(m.job.resources)), ())
            for m in members]


def _send_as_one_job(plan: LaunchPlan, *, gn: GroupNames, container: Path,
                     script: str, members, jobs, machine, time_s, told,
                     jobset: JobSet, what: str, redo: Optional[str] = None,
                     missing_header: Optional[str] = None,
                     **extra) -> Submission:
    """A WALK SENT AS ONE JOB -- the one send every walk takes (a benchmark's
    trials here, a queue's shelf, a run of points, a group, a sequence of
    groups; `job-system.md` § 6.0): its script written into ``container``'s
    ``launch/`` (an ``ask`` writes nothing), then run here -- ``bash
    launch/<name>.run.sh`` -- or sent as one scheduler job through the
    header its prep wrote, as prep wrote and placed it.  A header that is
    not there is the one answer (`_no_sbatch`: ``what`` and ``redo`` its
    words), or, on a machine with a queue, ``missing_header`` where the
    caller's prep has its own way back.  ``extra`` are the submission's own
    fields (its ``rides``, a refusal's hint, a sequence's record and
    preview).  The submission is added to ``plan`` and returned."""
    base, mode = plan.base, plan.mode
    if mode != "ask":
        open_container(base, gn.path(container), plan.writes)
        plan.writes.text(gn.path(container, GROUP_RUN_SCRIPT), script)
    if mode == "direct":
        sub = Submission(gn.stem, ["bash", gn.walked(GROUP_RUN_SCRIPT)],
                         container, True, list(members),
                         log=gn.path(container, GROUP_LOG), **extra)
        plan.submissions.append(sub)
        return sub
    header = gn.path(container, GROUP_HEADER)
    if _needs_header(mode, machine) and not header.is_file():
        raise SubmitError(
            missing_header if missing_header and machine.kind.queue
            else _no_sbatch(what, gn.walked(GROUP_HEADER),
                            base=base, told=told, machine=machine,
                            redo=redo))
    if header.is_file():
        plan.reads.append(_as_found(header, base))
    sent, placement, cmd, outputs_in = _sbatch_request(
        header=header, placement=_placed_by_prep(jobs), time_s=time_s,
        job_name=_scheduler_job_name(jobset, gn.stem),
        script=gn.walked(GROUP_HEADER), run_args=(),
        machine=machine)
    sub = Submission(gn.stem, cmd, container, False, list(members),
                     placement=placement, sent=sent, header=header,
                     machine=machine, outputs_in=outputs_in, **extra)
    plan.submissions.append(sub)
    return sub


def _plan_bench_here(jobset: JobSet, base: Path, *,
                     trial_timeout_s: Optional[int]) -> LaunchPlan:
    """A benchmark's trials run HERE (``--mode direct``, no trial named):
    one submission walking every trial not yet launched, in the sweep's
    order, through the one walk script (:func:`_walk_script`) -- as a shelf
    walks its trials on a queue -- each under the per-trial bound when one
    is given, and told its own card's wall; a trial launched before is
    passed over by name (:func:`_bench_trials`)."""
    plan = LaunchPlan(base, "direct", [])
    pending = _bench_trials(jobset, base, plan, mode="direct")
    if not pending:
        raise _all_launched(jobset, base, count=len(jobset.jobs))
    # THE ONE PARENT THAT SEES EVERY TRIAL -- the benchmark's container,
    # as a shelf's walk runs from it on a queue.
    container = _one_container(pending, base)
    gn = GroupNames.of_trials()
    script = _walk_script(
        gn.stem, _walk_of(pending, container),
        where="this benchmark's unlaunched trials, run here",
        log=gn.walked(GROUP_LOG), bound_s=trial_timeout_s,
        walls=[_wall_s(m.job.resources) for m in pending])
    _send_as_one_job(plan, gn=gn, container=container, script=script,
                     members=pending, jobs=[m.job for m in pending],
                     machine=None, time_s=None, told=None, jobset=jobset,
                     what=gn.stem, rides="rides the group")
    return plan


def _plan_shelf(jobset: JobSet, base: Path, pending: List[_Member],
                names: GroupNames, members, plan: LaunchPlan, *, machine,
                trial_timeout_s: Optional[int], told,
                time_s: Optional[int] = None) -> Submission:
    """One shelf's submission: the walk of ``pending`` -- its trials still
    to run, each planned and gated once (:func:`_bench_trials`) -- planned
    in ``plan`` and written by the send, and the line sending the header
    its prep wrote for all its trials, ``members``, as it is.  A dry run
    and an `ask` write nothing (`job-system.md` § 6.0, step 3).
    """
    # L3 (roadmap 7.10, user 2026-08-24): the shelf's own machinery -- its
    # walk, its header, its log, and the scheduler's stdout/err -- lives in
    # ``launch/`` beside the trial directories, not among them.
    container = _one_container(pending, base)
    # THE ATTEMPT, NOT THE TRIAL (`project-layout.md` § 1.5a).  Each member's
    # ``run_dir`` is the one answer to "where does this trial run", and the
    # gates asked it (:func:`_bench_trials`).  Each trial is handed its own
    # -np / -omp: the shield against what the allocation tells each run.
    script = _walk_script(
        names.stem, _walk_of(pending, container),
        where="ONE allocation, this shelf's unlaunched trials",
        log=names.walked(GROUP_LOG), bound_s=trial_timeout_s)
    # A SHELF THE SCHEDULER REFUSES keeps its trials pending -- no launch
    # record -- so launching the benchmark again sends exactly them, the
    # record the launch writes as it sends a shelf keeping the next launch
    # from measuring its trials twice (the unit 11 review, 2026-10-05).
    # Sent as the header its prep wrote for all its trials, ``members``.
    return _send_as_one_job(
        plan, gn=names, container=container, script=script, members=pending,
        jobs=members, machine=machine, time_s=time_s, told=told,
        jobset=jobset, what=names.stem, rides="rides the group",
        refusal_hint=("\n  Its trials stay pending: launch the benchmark "
                      "again once the ask fits -- the shelves already "
                      "queued are skipped."))


def _walked_start(base, place, pdir, start) -> HandOver:
    """A walked point's hand-over from the point it starts from in this run:
    its files, copied by the loop step just before it runs."""
    at = RunRef.at(base, place.point(start.source.rel))
    return HandOver(pdir, CONTINUED, source=at,
                    files=tuple((at, f) for f in start.files), walk=True)


def _points_walk(plan: LaunchPlan, m: "_Member", calc, *, mode: str,
                 inside: Optional[Inside] = None) -> "_Walk":
    """A RUN OF POINTS' WALK, BUILT -- the one walk of every kind's run of
    points (`execution/runs-of-points.md` § 3, operations 2-8 and 17):
    ``m``'s run
    -- its points as :func:`_plan_member` opened them -- planned from the
    pair's declaration (`points.PointsOf`) and its record in the kind table,
    its writes put into ``plan``; its caller sends it, or runs it as a
    group's step.  No kind, phase or file of one is named here.

    **The run is the member**: one launch record, written at ``run-<n>/``
    by the one sender.  THE POINTS are the run's opened points and, warm,
    each point the newest launched run's index lists as PLANNED BY a point
    this launch takes over -- a planner's points belong to its computation,
    taken over with it, planned anew when it runs again.  Warm, each point
    DONE in the newest launched run is taken over (its folder whole but the
    engine's scratch, its record naming the run that computed it, one hop);
    the rest are walked -- a planned point opened again from its
    container's copy of its prepared folder with the inputs its planning
    wrote, a point whose relaunch is
    *continue* given its job's warm files and, where its kind says so, the
    line of its deck it goes on from (`points.PointsOf.continues_at`,
    written by `materialize.write_deck_line`), every other walked point its
    START, one hand-over recorded now and copied by the walk just before it
    runs -- a *continue* point its last run left none of its warm files, or
    one its kind says cannot go on from what it left, among them, its
    kind's reason said.  A run that has ended and took nothing -- no point
    done, no point going on from what it left -- LEFT NOTHING TO GO ON FROM:
    its sentence said first (``_Member.left_nothing_in``, `job-system.md`
    § 5.4); one still going is not said so.
    Cold, or at a first launch, nothing is taken over; a first launch of a
    calculation that reuses a finished one takes that one's points over by
    the reuse's own rule (`engines/transport-reuse.md`).  A run CONTINUING FROM
    ANOTHER STAGE'S RUN (``m.continuation``: a first launch's default, or a run
    named by ``--from``) takes over the points its kind carries, done there,
    and nothing of the stage's own runs -- each named for this stage, its
    record the point that computed it, its entry what that run knew of it (a
    sweep's later stage, the first stage's relaxation, `engines/vibration.md`
    § 5.9).  Every point done: refused, naming ``--cold``.

    THE WALK runs round by round -- the rounds in the order the listing
    first meets them, each round's points in the listing order -- a step
    per walked prepared point, needing its walked needs, and a loop step
    per container whose planned points or planner this walk runs; where
    the rung keeps the engine's scratch in a folder of the run's own
    (`Job.scratch_dir`), it empties it as each round begins and when it
    ends.  The run's INDEX is written with every point in the listing
    order.  The walk is the one walk script (:func:`_walk_script`); the
    header is its prep's.  Run here, each point is told its card's wall,
    and where its points share the stage's one wall the run's start is
    stated once (`running-a-job.md` § 3.6)."""
    from ..calcdirs import RunPlace
    from ..identity import next_run_words
    from ..kind_table import WALL_ONE, description_part
    from ..runpoints import (CARRIED, CONTINUE, add_point, empty_index, entry_of,
                             index_at, index_path, pick_empty, planned_by,
                             taken_over_unplanned,
                             rows_of, write_index)
    from ..runrecord import launch_record
    from .continuation import continues_at, point_done, warm_files_in
    from .materialize import (bring_files, open_run, take_over,
                              write_deck_line)
    from .points import points_of, record_of, record_part
    base, task = Path(calc.base), calc.task
    job, names, stage = m.job, m.names, m.job.name
    stage_dir, run, prev = m.container, m.run_dir, m.ran
    cont = m.continuation
    # THE RUN'S PLACES AND ITS NEWEST LAUNCHED RUN'S, composed by the one
    # door (`calcdirs.RunPlace`, `runs-of-points.md` § 2.4).
    place = RunPlace.of(run)
    last = RunPlace.of(prev) if prev is not None else None
    declared, record = points_of(task), record_of(task)
    # WHETHER ITS KIND PICKS its containers' points (`runs-of-points.md`
    # § 1.2, *The kind's pick*): its kind table's steps name the moment.
    picks = bool((record.steps or {}).get("pick"))
    # ITS KIND'S REUSE OF A FINISHED CALCULATION, the part its description
    # names, or ``None``: the kind reuses nothing (`kind_table.REUSE_DOORS`).
    reuse = description_part(str(task.calculation), "reuse")
    prev_launch = launch_record(prev) if prev is not None else None
    prev_index = None
    # WARM FROM ITS OWN NEWEST LAUNCHED RUN -- not cold, and continuing from
    # no other stage's run, which takes its place.
    own = prev is not None and not m.cold and cont is None
    if own:
        # ITS INDEX, read for what a warm launch takes over (§ 3, op. 2);
        # a cold one takes nothing from it.
        try:
            prev_index = index_at(prev, names)
        except ValueError as exc:
            # COLD READS NO INDEX: the way on (`job-system.md` R-L21).
            raise _warm_impossible(stage, RunRef.at(base, prev), str(exc),
                                   base=base) from None
    # THE POINTS CARRIED FROM THE RUN IT CONTINUES FROM, each by its folder
    # there, and that run's index -- what it knew of each.
    carried_in: Dict[str, Path] = {}
    src_index = src_names = src_run = None
    if cont is not None:
        from .continuation import carried_points
        src_run = base / cont.source
        src_names = calc.home(cont.stage).names
        carried_in = {pt.rel: pdir
                      for pdir, pt in carried_points(calc, stage, cont)}
        try:
            src_index = index_at(src_run, src_names)
        except ValueError as exc:
            # COLD READS NO INDEX: the way on (`job-system.md` R-L21).
            raise SubmitError(
                f"{stage}: {exc}\n  Launch it cold instead, taking nothing "
                f"from {cont.source}:\n"
                + block(launch_lines(TASK, stage, base=base,
                                     typed=(("--cold", True),)))) from None

    def _done(pt) -> bool:
        # DONE IN THE NEWEST LAUNCHED RUN, by the one done door -- what a
        # warm launch takes over (`runs-of-points.md` § 4.2).
        if not own or not last.point(pt.rel).is_dir():
            return False
        return point_done(calc, stage, prev, last.point(pt.rel), pt, names)[0]

    # THE RUN'S POINTS (§ 3, op. 2), in the listing order: those its opener
    # opened, then each planned point taken with a planner taken over.
    containers = tuple(declared.containers(calc, stage))
    done = {pt.rel: _done(pt) or pt.rel in carried_in
            for _p, pt in m.points}
    carried = (planned_by(prev_index, [r for r, d in done.items() if d])
               if prev_index is not None else [])
    planned = [(place.point(e["rel"]), declared.point_of(e))
               for e in carried]
    done.update((pt.rel, _done(pt)) for _p, pt in planned)
    calls = list(m.points) + planned
    is_planned = {pt.rel for _p, pt in planned}
    # A FIRST LAUNCH IN A CALCULATION THAT REUSES A FINISHED ONE takes that
    # calculation's points over, by its kind's reuse -- each matched by what
    # this launch's gather gives it (`engines/transport-reuse.md`); --cold
    # takes none.
    across = (reuse.takes_over(calc, stage, [pt for _p, pt in m.points],
                               m.took)
              if reuse is not None and m.first and not m.cold else None)
    taken = [(pdir, pt) for pdir, pt in calls if done[pt.rel]]
    walked = [(pdir, pt) for pdir, pt in calls if not done[pt.rel]
              and (across is None or not across.covers(pt))]
    if not walked and across is not None:
        # BOTH WAYS ON, each its line (`job-system.md` R-L18): its group
        # prepared again, which copies the stage in, or a cold launch.
        from .commands import prep_of
        raise SubmitError(
            f"{stage}: {across.refusal()}:\n"
            + block(prep_of([stage], calc=calc))
            + "or, to run them all here instead, launch it cold:\n"
            + block(launch_lines(TASK, stage, base=base,
                                  typed=(("--cold", True),))))
    # A PLANNER CARRIED FROM ANOTHER STAGE'S RUN PLANS THIS STAGE'S POINTS
    # AGAIN (`runs-of-points.md` § 1.2, § 3; `engines/vibration-raman.md` § 3):
    # what it planned there belongs to that run's computation and is never
    # carried, so this walk plans its own -- a Refine Raman stage's
    # force-constant call, its optical calls.  So does a planner taken over
    # from the stage's own run that took it over too (its ``taken_from``) and
    # lists no point it planned: that run's planning never ran, or failed.
    def _plans_again(c) -> bool:
        if c.planner.rel in carried_in:
            return True
        if prev_index is None or not done.get(c.planner.rel):
            return False
        return taken_over_unplanned(prev_index, [c.planner.rel])
    plans_again = [c for c in containers if _plans_again(c)]
    if not walked and not plans_again:
        # EVERY POINT DONE: refused, whatever became of the run's result,
        # which `jobset consolidate` writes (`runs-of-points.md` § 3,
        # op. 17).
        raise SubmitError(
            f"{stage}: every {record.unit} of "
            f"{rel_to(base, prev) if own else cont.source} is done, so a "
            f"warm launch has nothing to run -- to run them all again, "
            f"launch it cold:\n"
            + block(launch_lines(TASK, stage, base=base,
                                 typed=(("--cold", True),))))
    walked_rels = {pt.rel for _p, pt in walked}
    every = [pt for _p, pt in calls]
    # THE POINTS TAKEN OVER, each copied by the one copier
    # (`materialize.take_over`), and where its kind reuses a finished
    # calculation, the energies it shares with it
    # (`engines/transport-reuse.md`).  Its one record is its index entry's
    # ``taken_from``: the point that COMPUTED it, one hop -- a point the run it
    # comes from took over itself names that point's origin, as that run's
    # index says; one it walked is its own (`execution/runs-of-points.md` § 3,
    # op. 3).
    opened = {pt.rel for _p, pt in m.points}
    taken_from: Dict[str, str] = {}
    for pdir, pt in taken:
        if pt.rel not in opened:
            open_run(base, pdir, plan.writes)
        # FROM THE RUN IT CONTINUES FROM, named for this stage; else from
        # its own newest launched run.
        src = carried_in.get(pt.rel)
        if src is not None:
            take_over(base, pdir, src, plan.writes,
                      restage=(src_names, names))
            hop = (entry_of(src_index, pt.rel) or {}) if src_index else {}
        else:
            src = last.point(pt.rel)
            take_over(base, pdir, src, plan.writes)
            hop = (entry_of(prev_index, pt.rel) or {}) if prev_index else {}
        taken_from[pt.rel] = (hop.get("taken_from")
                              or str(RunRef.at(base, src)))
        if reuse is not None:
            reuse.carry_shared(src, pdir, plan.writes, root=base)
    # THE POINTS TAKEN OVER FROM THE FINISHED CALCULATION, into their folders
    # beside what the gather gave them (the reuse part's `take_into`).
    if across is not None and across.taken:
        reuse.take_into(calc, across.taken, m.points, plan.writes,
                        given=[t["file"] for t in m.took])
        taken_from.update((t.point.rel, t.taken_from)
                          for t in across.taken)
    # A PLANNED POINT RUN AGAIN: opened from its container's copy of its
    # prepared files -- the copy this run keeps, as its planner fills a
    # point it plans -- with the inputs its planning wrote in the last run,
    # never its outputs (§ 3, op. 6).
    inputs = {c.planner.rel: c.inputs for c in containers}
    copies = {c.point.prepared: place.point(c.point.rel) for c in containers}
    for pdir, pt in walked:
        if pt.rel not in is_planned:
            continue
        open_run(base, pdir, plan.writes)
        # WHAT IS ITS OWN, never the run's programs: it runs the container's
        # (`runs-of-points.md` § 1.2, *What a planned point's folder holds*).
        bring_files(calc, job, copies[pt.prepared], pdir, plan.writes,
                    planned=True)
        for f in inputs.get(entry_of(prev_index, pt.rel)["planned_by"], ()):
            if (last.point(pt.rel) / f).is_file():
                plan.writes.copy(last.point(pt.rel) / f, pdir / f)
        # ITS START'S RECORD, as its planner wrote it the first time (§ 3,
        # op. 5, 6): the point it starts from in this run, its files copied
        # by the loop step just before it runs.
        start = declared.start_of(calc, stage, pt, every)
        if start.source is not None:
            hand_over(base, _walked_start(base, place, pdir, start),
                      plan.writes)
    # EVERY WALKED POINT THAT SHARES ENERGIES is given them (`_shares`).
    for pdir, pt in walked:
        if pt.rel not in is_planned:
            _shares(calc, job, place.prepared(pt.prepared), pdir, pt,
                    last.point(pt.rel) if last is not None else None,
                    plan.writes)
    # EACH WALKED PREPARED POINT'S START, round by round: a point whose
    # relaunch is *continue* takes its job's warm files from its last run's
    # folder, copied with the plan (§ 3, op. 4); any other its start, one
    # hand-over recorded now and copied by the walk just before it runs, its
    # source a point this walk may finish first (op. 5).
    def _deck(pt) -> Path:
        return place.prepared(pt.prepared) / job.script
    rounds: Dict[str, int] = {}
    entries: Dict[str, dict] = {}
    for _p, pt in calls:
        prior = (entry_of(src_index, pt.rel) if pt.rel in carried_in
                 and src_index is not None
                 else entry_of(prev_index, pt.rel)
                 if prev_index is not None else None)
        if pt.rel in is_planned:
            # ITS IDENTITY IS ITS PLANNING'S, kept with it.
            e = {k: prior[k] for k in ("words", "phase", "round",
                                       "must_hold", "verdict_counts",
                                       "facts")}
            e["planned_by"] = prior.get("planned_by")
        else:
            e = {**declared.entry(calc, stage, pt, _deck(pt)),
                 "must_hold": declared.must_hold(calc, stage, pt,
                                                 place.point(pt.rel),
                                                 deck=_deck(pt)),
                 "verdict_counts": declared.verdict_counts(pt)}
        if pt.rel in taken_from and prior is not None:
            # A POINT TAKEN OVER keeps what its computing run knew of it.
            e.update({k: prior.get(k) for k in CARRIED if k != "facts"},
                     facts={**e["facts"], **(prior.get("facts") or {})})
        entries[pt.rel] = e
        rounds.setdefault(e["round"], len(rounds))
    listing = {pt.rel: k for k, (_p, pt) in enumerate(calls)}
    order = sorted([(pdir, pt) for pdir, pt in walked
                    if pt.rel not in is_planned],
                   key=lambda pp: (rounds[entries[pp[1].rel]["round"]],
                                   listing[pp[1].rel]))
    scratch_at = place.walked(job.scratch_dir) if job.scratch_dir else None
    empties: Dict[int, str] = {}
    seen_rounds: set = set()
    steps, said, needs = [], [], []
    # EACH WALKED POINT'S START, its session log -- the walk refuses where
    # one is there already: a run starts once (`_walk_script`).
    started = [place.walked(pt.rel, names.name(ROLE_SESSION_LOG))
               for _p, pt in walked if pt.rel in is_planned]
    # ...AND A PICKING CONTAINER'S NEXT-POINT: its first pick is this run's
    # walk begun (§ 1.2, *The kind's pick*, rule 3).
    started += [place.walked(c.point.rel, NEXT_POINT_FILE)
                for c in containers if picks]
    step_of: Dict[str, int] = {}
    needs_of: Dict[str, List[str]] = {}
    #: Whether a walked point is given its warm files from its last run.
    warmed = False
    for pdir, pt in order:
        rnd = entries[pt.rel]["round"]
        if scratch_at and rnd not in seen_rounds:
            empties[len(steps)] = scratch_at
        seen_rounds.add(rnd)
        start = declared.start_of(calc, stage, pt, every)
        before: tuple = ()
        words = ""
        # A POINT CONTINUED FROM ITS OWN LAST RUN, where it ran there
        # (§ 3, op. 4): its warm files handed over where its kind says it
        # goes on from them (`continuation.warm_left`, the one question),
        # and the line of its deck it goes on from; else walked from its
        # start, as a first run walks it, its kind's reason said after.
        ran_there = (warm_files_in(job, last.point(pt.rel))
                     if declared.relaunch_of(pt) == CONTINUE and own
                     else [])
        goes = (continues_at(calc, stage, pt, last.point(pt.rel))
                if ran_there else None)
        files = ()
        if ran_there:
            at = RunRef.at(base, last.point(pt.rel))
            files = tuple((at, f) for f in warm_left(calc, stage, job, pt,
                                                     last.point(pt.rel)))
        if files:
            warmed = True
            h = HandOver(pdir, CONTINUED, source=at, files=files)
            hand_over(base, h, plan.writes)
            if goes is not None:
                # THE ONE LINE LAUNCH WRITES INTO A DECK (`architecture.md`
                # § 2.2): where its kind says it goes on.
                write_deck_line(pdir / Path(job.script).name, goes.line,
                                plan.writes)
            # A FILE WRITTEN AS ITS RUN ENDED carries the WARNING in
            # the walk's words and the ledger (`job-system.md` § 5.4).
            warned = h.written_as_ended(base, names.label)
            words = (f" (from {last.walked(pt.rel)}: "
                     + ", ".join(f + (f" -- WARNING: {warned[f]}"
                                      if f in warned else "")
                                 for _a, f in files)
                     + (f"; {goes.words}" if goes is not None else "")
                     + ")")
        elif start.source is not None and start.files:
            h = _walked_start(base, place, pdir, start)
            hand_over(base, h, plan.writes)
            # WHAT THE WALK COPIES just before the point runs, each named
            # from the stage's folder by the folder door (§ 2.4).
            before = tuple((place.walked(start.source.rel, f),
                            place.walked(pt.rel)) for f in start.files)
            words = (f" (from {start.source.words()}'s "
                     f"{', '.join(start.files)})")
        if not files and goes is not None and goes.starts_over:
            # IT RAN AND CANNOT GO ON FROM WHAT IT LEFT: its kind's reason,
            # after the start its walk names (`continues_at`), within it as
            # how far a call went on is.
            words = (f"{words[:-1]}; {goes.words})" if words
                     else f" ({goes.words})")
        walked_needs = [n.rel for n in start.needs if n.rel in step_of]
        needs.append(tuple(step_of[r] for r in walked_needs))
        needs_of[pt.rel] = [n.rel for n in start.needs
                            if n.rel in walked_rels]
        step_of[pt.rel] = len(steps)
        steps.append((f"{stage}@{pt.rel}", place.walked(pt.rel),
                      names.run_script,
                      " ".join(_counts_of(job.resources)), before))
        started.append(place.walked(pt.rel, names.name(ROLE_SESSION_LOG)))
        said.append(pt.words() + words)
        plan.reads += [_as_found(place.prepared(pt.prepared) / f, base)
                       for f in (job.script, names.run_script)]
    def step_alone(prepared, pdir, rel, script, words):
        # A STEP ALONE IN A POINT'S FOLDER, from this prep's script copied
        # there with this prep's bundles beside it -- never the copies the
        # point was taken over with: what prep wrote is what runs.
        mine = place.prepared(prepared) / script
        from ..runwrap import BUNDLES
        for f in (script, *sorted(BUNDLES)):
            if f == script or (mine.parent / f).is_file():
                plan.writes.copy(mine.parent / f, pdir / f)
        needs.append(())
        steps.append((f"{stage}@{rel}", place.walked(rel), script, "", ()))
        said.append(words)
    # EACH PLANNER TAKEN OVER THAT PLANS AGAIN: its step after the engine
    # alone, from its plan script -- a step before its container's loop
    # step, which needs it.
    for c in plans_again:
        script = names.name(ROLE_PLAN_SCRIPT)
        step_of[c.planner.rel] = len(steps)
        step_alone(c.planner.prepared, place.point(c.planner.rel),
                   c.planner.rel, script,
                   f"{c.planner.words()} taken over, planning this stage's "
                   f"{record.unit}s again")
    # A LOOP STEP PER CONTAINER whose planned points or planner this walk
    # runs -- or whose planner, carried, plans them again: the points its
    # kind's pick names, each seeded just before it runs, the ones taken
    # over passed by name (§ 3, op. 2; § 1.2, *The kind's pick*).
    again_planned = {c.planner.rel for c in plans_again}
    for c in containers:
        again = [pt for _p, pt in walked if pt.rel in is_planned
                 and entries[pt.rel]["planned_by"] == c.planner.rel]
        if (c.planner.rel not in walked_rels and not again
                and c.planner.rel not in again_planned):
            continue
        start = declared.start_of(calc, stage, c.point, every)
        needs.append(tuple(step_of[n.rel] for n in start.needs
                           if n.rel in step_of))
        steps.append((f"{stage}@{c.point.rel}",
                      place.walked(c.point.rel),
                      WalkLoop(run_sh=names.run_script,
                               args=" ".join(_counts_of(job.resources)),
                               skip=tuple(place.point(pt.rel).name
                                          for _p, pt in taken
                                          if pt.rel in is_planned
                                          and entries[pt.rel]["planned_by"]
                                          == c.planner.rel),
                               before=(tuple(place.walked(start.source.rel, f)
                                             for f in start.files)
                                       if start.source is not None else ()),
                               home=place.walked(c.point.rel),
                               pick=names.name(ROLE_PICK_SCRIPT),
                               next=place.walked(c.point.rel,
                                                 NEXT_POINT_FILE),
                               finish=names.name(ROLE_FINISH_SCRIPT)),
                      "", ()))
        # WHAT IT OPENS AGAIN -- a picking kind's not all to run: its pick
        # chooses (§ 1.2, *The kind's pick*).
        said.append(f"the {record.unit}s planned by "
                    f"{c.planner.words()}, in {place.walked(c.point.rel)}/"
                    + ((f" ({len(again)} not done, its pick choosing which "
                        f"run)" if picks else f" ({len(again)} to run again)")
                       if again else ""))
    # THE RUN'S INDEX (§ 3, op. 7): every point in the listing order, the
    # kind table's record copied, the kind's facts about the run -- those
    # of the run whose planner this launch took over carried.
    planner_taken = any(done.get(c.planner.rel) for c in containers)
    index = empty_index(
        stage=stage, record=record,
        facts=declared.run_facts(
            calc, stage,
            carried=((prev_index or {}).get("facts") if planner_taken
                     else None),
            deck=_deck(calls[0][1])))
    for _p, pt in calls:
        e = entries[pt.rel]
        add_point(index, rel=pt.rel, words=e["words"], phase=e["phase"],
                  round=e["round"], needs=needs_of.get(pt.rel, ()),
                  must_hold=e["must_hold"],
                  verdict_counts=e["verdict_counts"],
                  planned_by=e.get("planned_by"),
                  taken_from=taken_from.get(pt.rel), facts=e["facts"],
                  outcome=e.get("outcome"), verdict=e.get("verdict"))
    # THE DRY PICK (§ 1.2, *The kind's pick*, rule 10): the kind's pick
    # asked here, as the next walk will see the run -- the done points
    # taken over, none picked yet -- by the record's `queue` part, resolved
    # here (§ 2.1).  Nothing to pick and no other point to walk: NO POINT
    # RUNS -- a finished run refused, in the kind's words of why nothing is
    # left; any other run's end run alone, in the container, the pick's end
    # recorded so it stamps the rest *left out*.
    if (picks and containers and walked and not plans_again
            and all(pt.rel in is_planned for _p, pt in walked)):
        dry = record_part(task, "queue")(rows_of(index, run),
                                         index.get("facts"), stage_dir)
        if not dry.turns:
            if own:
                _none_left(calc, stage, prev, names, prev_launch,
                           dry.none_left)
            pick_empty(index, dry.why_left_out)
            steps.clear(), needs.clear(), said.clear(), empties.clear()
            c = containers[0]
            script = names.name(ROLE_FINISH_SCRIPT)
            step_alone(c.point.prepared, place.point(c.point.rel),
                       c.point.rel, script,
                       f"its end alone -- nothing to pick: {dry.none_left}")
    write_index(index_path(run, names), index, plan=plan.writes)
    # WHAT THE RUN TAKES FROM THE RUN IT CONTINUES FROM: a point taken
    # over, or a walked point's warm files -- warm from its own newest
    # launched run, nothing of it is a run that LEFT NOTHING TO GO ON FROM
    # (`job-system.md` § 5.4, the one definition), said so, and walked as
    # its first run was.
    takes = bool(taken) or warmed
    # WHAT IT TAKES OVER, by the one composer (`runrecord.took_over_said`),
    # each with its run.
    own_taken = [pt.words() for _p, pt in taken if pt.rel not in carried_in]
    walk = ((f"gathers {_gathered_from(m.took)}; " if m.took else "")
            + (took_over_said(own_taken, RunRef.at(base, prev)) + "; "
               if own_taken else "")
            + (took_over_said([pt.words() for _p, pt in taken
                               if pt.rel in carried_in], cont.source) + "; "
               if carried_in else "")
            # WHAT IT TAKES OVER FROM THE FINISHED CALCULATION, and why a
            # point that calculation holds runs here (`Takes.said`).
            + (across.said() if across is not None else "")
            + f"runs {', '.join(said)}")
    # WHAT THE RUN CONTINUES FROM -- the run named or carried from, or warm
    # its own newest launched run -- said once, by the run's launch record,
    # where it takes something from it (`project-layout.md` § 1.6.3).
    source = (RunRef.read(cont.source) if cont is not None
              else RunRef.at(base, prev) if own else None)
    read_from = place.prepared(order[0][1].prepared if order
                               else containers[0].point.prepared)
    member = dataclasses.replace(
        m, read_from=read_from, walk=walk,
        # A RUN THAT HAS ENDED AND LEFT NOTHING TO GO ON FROM, said as a run
        # of one's is (`runs-of-points.md` § 3), by the one door
        # (`continuation.ended_with_nothing`) handed what the walk takes --
        # its state asked first: one still going has not left what it will
        # leave (`job-system.md` § 5.4).
        left_nothing_in=(str(RunRef.at(base, prev))
                         if own and ended_with_nothing(
                             calc, stage, prev, took_nothing=not takes)
                         else None),
        # THE RUN IT CONTINUES FROM, said by its launch record alone
        # (`job-system.md` § 5.4, *One hand-over*): a hand-over of no file.
        hands=tuple(m.hands) + ((HandOver(run, CONTINUED, source=source),)
                                if source is not None and takes else ()))
    gn = GroupNames.of_points(names.stem)
    script = _walk_script(
        gn.stem, steps, where=f"{stage}'s run of points, {run.name}",
        member_word="step", log=gn.walked(GROUP_LOG),
        needs=(needs if any(needs) else None),
        empties=empties, empty_at_end=scratch_at,
        walls=([_wall_s(job.resources)] * len(steps)
               if _own_walls(mode, inside) else None),
        one_start=record.wall == WALL_ONE, tag="walk", started=started,
        again=next_run_words(stage))
    return _Walk(member, script, gn, stage_dir)


@dataclass(frozen=True)
class _Walk:
    """A run of points' walk, built (:func:`_points_walk`): the member it
    walks, its script, its names, and the stage folder it is written into
    and runs from."""
    member: "_Member"
    script: str
    gn: GroupNames
    stage_dir: Path


def _send_walk(plan: LaunchPlan, w: _Walk, calc, *, machine,
               time_s: Optional[int], told) -> None:
    """A RUN OF POINTS' WALK, SENT (:func:`_send_as_one_job`): written into
    the stage's ``launch/`` and run here, or sent as one scheduler job
    through the walk's one header, as its prep wrote and placed it: one
    allocation walking every point, their walls summed (`group.envelope`,
    `prep.prep_calculation`)."""
    _send_as_one_job(plan, gn=w.gn, container=w.stage_dir, script=w.script,
                     members=[w.member], jobs=[w.member.job],
                     machine=machine, time_s=time_s, told=told,
                     jobset=calc.jobset, what=w.gn.stem,
                     redo=_redo(calc, w.member.job), rides="rides the sweep")


def _none_left(calc, stage: str, prev: Path, names, launch,
               nothing: str) -> None:
    """NOTHING LEFT TO PICK in ``prev``, some point of it short of done --
    ``nothing``, the kind's words of why (`runs-of-points.md` § 1.2, *The
    kind's pick*, rule 10): a run its one state door calls finished
    (`continuation.points_state`, § 4.4) is refused in those words, whatever
    became of its result; any other has its end run alone, and this
    returns (§ 3, op. 17)."""
    from .continuation import points_state
    state, _detail, _rows = points_state(calc, stage, prev, names,
                                         launch=launch)
    if state == "finished":
        raise SubmitError(
            f"{stage}: {rel_to(Path(calc.base), prev)} is finished and a "
            f"launch again has nothing to run -- {nothing}")


def _shares(calc, job, prepared: Path, folder: Path, pt, held,
            writes) -> None:
    """WHAT A POINT SHARES, given it at a launch that walks it -- a rung
    that runs once, its one point (``None``), the run itself
    (`engines/transport-reuse.md`): nothing where its kind reuses no finished
    calculation (its description's ``reuse`` part) or the deck its prep wrote
    in ``prepared`` shares nothing (the part's ``shared_into``, which answers
    it); else from ``held`` -- the newest run here, at the point -- when its
    ``shared/`` holds them whole, or from the point that deck names -- refused,
    in the launch's words, when neither is there."""
    from ..kind_table import description_part
    reuse = description_part(str(calc.task.calculation), "reuse")
    if reuse is None:
        return
    try:
        reuse.shared_into(calc, folder, pt, prepared / job.script, held,
                          writes)
    except ValueError as exc:
        raise SubmitError(f"{job.name}: {exc}") from None


def _gathered_now(calc, stage: str):
    """A rung's gather, read now -- the one its pair names (`ready.gather_of`;
    a transport rung's, three gates) -- or the refusal, in the gather's
    words, before anything is sent (`job-system.md` § 6.0, step 1).  Asked
    only for a rung whose kind names its inputs (`--gather`, checked at
    the launch's door)."""
    from .errors import user_error_as_prep
    from .ready import gather_of
    gather_sources = gather_of(calc.task)
    with user_error_as_prep():
        return gather_sources(calc, stage)


def _gather_sweep(base: Path, run: Path, points, got, writes
                  ) -> Tuple[List[dict], Tuple[HandOver, ...]]:
    """A swept run given its gather: each point's into its folder, with its
    record, and the run's own record of what every point takes from one run
    -- the record alone, the files each point's (`engines/transport.md`
    § 2a.11); returns the gather as the ledger records it, and the run's
    own hand-over."""
    by_point = {pt: inputs for pt, inputs in got}
    whole = gather_into(base, run,
                        list(dict.fromkeys(fi for inputs in by_point.values()
                                           for fi in inputs
                                           if all(fi in other for other
                                                  in by_point.values()))),
                        writes, record_only=True)
    for pdir, pt in points:
        gather_into(base, pdir, by_point.get(pt, []), writes)
    return ([row for pt, inputs in got for row in _took(inputs, pt)],
            _hands(whole))


def _carry_sweep_gather(prev_run: Path, run: Path, points, writes, *,
                        base: Path, stage: str) -> Tuple[HandOver, ...]:
    """A run of points launched again takes what its newest launched run
    gathered -- never gathered again (`job-system.md` § 5.4): the run's own
    record into the new run, and each point's into its point, by the one
    carry (:func:`_carry_the_gather`).  Returns the run's own hand-over."""
    from ..calcdirs import RunPlace
    whole = _carry_the_gather(prev_run, run, writes, base=base, stage=stage,
                              record_only=True)
    last = RunPlace.of(prev_run)
    for pdir, pt in points:
        _carry_the_gather(last.point(pt.rel), pdir, writes, base=base,
                          stage=stage)
    return _hands(whole)


def _placed_on(placement, sent=None) -> Optional[dict]:
    """The queue prep placed the run on -> where this run was SENT, and with
    what wall and memory (``sent``, the request as sent: its wall the
    launch's ``--time`` when restated, `job-system.md` § 6.0) -- or ``None``
    when there was no placement (a direct run).

    The QUEUE half of `scheduler.md` R12: domain, partition, qos -- known
    the moment the scheduler accepts, and reachable before this field only by
    parsing the argv the same file records.  What the job LANDED ON is the
    monitor's to record, on the node, because a queued job has no node yet.
    """
    if placement is None:
        return None
    return {"domain": placement.name,
            "partition": placement.partition,
            "qos": placement.qos,
            **{f: getattr(sent, f) for f in ("time", "mem")
               if getattr(sent, f, None) not in (None, "")}}


def _hands(*hands: Optional[HandOver]) -> Tuple[HandOver, ...]:
    """The hand-overs a run takes, those there are."""
    return tuple(h for h in hands if h is not None)


def _member_facts(s: "Submission") -> Dict[str, object]:
    """What the ledger records of each member beyond its name
    (`feedback_decision_ledger`): the run it goes into, and a walked
    member's plan -- which points are taken over and which walked, from
    what (:attr:`_Member.walk_said`) -- so a sweep's history reads from the
    ledger, not the terminal alone."""
    runs = {m.name: rel_to(m.base, m.run_dir) for m in s.members}
    walks = {m.name: m.walk_said for m in s.members if m.walk}
    return {"runs": runs, **({"walks": walks} if walks else {})}


def _record_launch(m: "_Member", *, mode: str, command: List[str],
                   job_id: Optional[str] = None, placement=None,
                   sent=None, scheduler: Optional[dict] = None,
                   inside: Optional[Inside] = None) -> None:
    """Write member ``m``'s launch record in the folder its run runs in
    (`runrecord.write_launch`) -- carrying what it continues from, its own
    hand-over (`job-system.md` § 5.4).  ``placement`` and ``scheduler`` are passed because submission is what
    knows where the job went and where its scheduler writes of it, and
    nothing downstream should have to work either out from a command
    line.  A run a group's launch ``inside`` a sequence's job sends records
    that job -- its mode, line, id, placement and scheduler as the
    sequence's launch record states them, and its name (`job-system.md`
    § 6.0, *A sequence of groups*)."""
    from ..runrecord import write_launch
    cont = m.continued
    said = (inside.run_said(m) if inside is not None else
            {"mode": mode, "command": command, "job_id": job_id,
             "placed_on": _placed_on(placement, sent),
             "scheduler": scheduler, "sequence": None})
    write_launch(m.run_dir, mode=said["mode"],
                 command=said["command"], job_id=said["job_id"],
                 continued_from=cont.source if cont is not None else None,
                 placed_on=said["placed_on"], scheduler=said["scheduler"],
                 sequence=said["sequence"])


def _plan_group(calc, names: List[str], *, machine, mode: str, told,
                number: int, time_s: Optional[int] = None, inside: Optional[Inside] = None
                ) -> LaunchPlan:
    """ONE submission walking a GROUP's stages -- the description's group
    ``number``, its members ``names`` in the ladder's order, prepared as one
    job (`project-layout.md` § 1.6.6).  Each is planned as a stage alone is
    (:func:`_plan_member`: at its first launch, what it takes; launched
    again, warm -- `--cold` speaks for one stage, R-L9); the walk runs each
    one's own run script in its own run, and one that fails does not stop
    the others -- each told its own card's wall when run here.  The header
    is the one the group's prep wrote (`launch/<group>.sbatch`), its
    members' shared request (`group.envelope`, refused at prep, R-P13),
    sent as prep wrote it (`job-system.md` § 6.0); the walker is written at
    the send."""
    from .group import names_in_plan
    jobset, base = calc.jobset, Path(calc.base)
    jobs = [jobset.job(n) for n in names]
    # THE HEADER PREP WROTE, named by the rows it formed the job of.
    gn = names_in_plan(jobset, names)
    plan = LaunchPlan(base, mode, [], calc=calc)
    members: List[_Member] = []
    steps: list = []
    walls: List[Optional[int]] = []
    for job in jobs:
        m = _plan_member(calc, job, writes=plan.writes)
        if m.points is not None:
            # A RUN OF POINTS AMONG THE MEMBERS: its own walk -- its points
            # -- written beside its stage and
            # run as ONE STEP of the group's (`job-system.md` § 6.0, step 1:
            # "a run of points, its points"), its points told their walls
            # by it.
            w = _points_walk(plan, m, calc, mode=mode, inside=inside)
            walk = w.gn.walked(GROUP_RUN_SCRIPT)
            if mode != "ask":
                open_container(base, w.gn.path(w.stage_dir), plan.writes)
                plan.writes.text(w.gn.path(w.stage_dir, GROUP_RUN_SCRIPT),
                                 w.script)
            m = w.member
            steps.append((m.name, str(w.stage_dir.relative_to(base)), walk,
                          "", ()))
            walls.append(None)
        else:
            plan.reads += [_as_found(m.read_from / f, base)
                           for f in (job.script,
                                     m.names.run_script)]
            steps += _walk_of([m], base)
            walls.append(_wall_s(job.resources))
        members.append(m)

    # THE ONE WALK SCRIPT: the members in order, each its own run in its own
    # run folder; one that fails does not stop the others -- none builds on
    # another.
    script = _walk_script(
        gn.stem, steps,
        where="a group's one job: " + ", ".join(names),
        member_word="stage", log=gn.walked(GROUP_LOG),
        walls=walls if _own_walls(mode, inside) else None)
    # SENT AS ONE JOB (:func:`_send_as_one_job`), through the header the
    # group's prep wrote -- `--mode ask` asks over that line itself.
    _send_as_one_job(plan, gn=gn, container=base, script=script,
                     members=members, jobs=jobs, machine=machine,
                     time_s=time_s, told=told, jobset=jobset,
                     what=f"group {number}", redo=_redo(calc, jobs[0]),
                     rides="rides the group")
    return plan


def _molbuilder_env_entry(machine) -> str:
    """MOLBUILDER'S OWN ENVIRONMENT, entered by a walk whose steps run
    molbuilder -- a sequence of groups' (`job-system.md` § 6.0, *The walk*):
    the one bootstrap every generated script enters its environment by
    (`runwrap.env_bootstrap`), under ``set -e`` as a run script's is -- a
    preamble line that fails stops the walk there -- then the check every
    script makes after its activation: a walk whose activation did not
    give it molbuilder's python stops before any group, its log saying
    which and naming its repair (`runwrap.env_repair`, the host env's).
    The environment is installed on that machine, as every engine's
    is."""
    from ..envs.recipes import recipe_of_category
    from ..runwrap import (LOG_FUNCTION, WrapperError, env_bootstrap,
                           env_python_check, env_repair, host_env_name)
    host = host_env_name()
    try:
        boot = env_bootstrap(machine, host)
    except WrapperError as exc:
        raise SubmitError(str(exc)) from None
    return ("# --- molbuilder's own environment (job-system.md § 6.0) ---\n"
            + LOG_FUNCTION
            # THE WALK'S STEPS RUN WITHOUT `set -e` (a member that fails
            # leaves the rest to run); its bootstrap runs with it.
            + "set -e\n"
            + boot
            + "set +e\n"
            + env_python_check(host)
            + f"    _log ERROR \"molbuilder's environment '{host}' was not "
              f"entered -- CONDA_PREFIX is ${{CONDA_PREFIX:-<unset>}}, and "
              f"${{_mb_py:-<no python>}} is not there: "
              # Word for word inside the sentence's quotes, whatever the
              # checkout's path holds (`identity.in_double_quotes`).
              f"{in_double_quotes(env_repair(recipe_of_category(None)))}; "
              f"no group was "
              f"launched\"\n"
            + "    exit 1\n"
            + "fi")


def _plan_sequence(calc, jobset: JobSet, numbers: Sequence[int], *,
                   machine, mode: str, time_s: Optional[int], told,
                   one: bool) -> LaunchPlan:
    """A SEQUENCE OF GROUPS (`job-system.md` § 6.0, *A sequence of
    groups*): ONE submission whose walk launches each group named, in the
    description's order, as `launch task --group N --mode direct` launches
    it, on the job's node -- each planned when its turn comes, so each takes
    what it builds on from the runs the groups before it have just finished.

    Refused before anything is sent (R-L45): a flag that speaks for one
    stage (``one``); a group not prepared, or a group a sequence still going
    holds -- each group asked as its own launch asks it
    (:func:`_the_group`, `ready.held_by_sequence`); under ``submit`` or
    ``ask``,
    no header prep wrote for exactly these groups (`prep task --group …
    --one-job`).  The plan
    shows the first group's plan, made as its own launch makes it now -- its
    gates, its runs, what each takes -- and each group after it by its
    stages; it writes the sequence's walk and its launch record
    (`sequence.Record`), both before the job goes, since the job reads
    them."""
    import shlex
    from .commands import block, prep_sequence_lines
    from .group import sequence_in_plan
    from .ready import held_by_sequence, held_why
    from .sequence import Record, record_path, write_record
    base = Path(calc.base)
    if jobset.kind != KIND_LADDER:
        raise SubmitError("several groups go as one job in a task, and this "
                          "is a benchmark.")
    numbers = sorted(set(int(n) for n in numbers))
    if one:
        raise SubmitError(
            "--stage, --cold, --from and --gather speak for one stage, and "
            f"groups {', '.join(map(str, numbers))} go as one job of "
            "several groups -- launch that stage alone.")
    for n in numbers:
        # EACH GROUP AS ITS OWN LAUNCH ASKS IT: a job prep formed -- and
        # held by no sequence still going.
        _the_group(calc, group=n, only=None, one=False)
        held = held_by_sequence(calc, n, members=jobset.members(n))
        if held is not None:
            raise SubmitError(held_why(n, held, launching=True))
    # THE GROUPS AND THE HEADER PREP WROTE, by the plan's rows.
    groups = [{"number": n, "stages": list(jobset.members(n))}
              for n in numbers]
    names = sequence_in_plan(jobset, numbers)
    words = ", ".join(map(str, numbers))
    # THE FIRST GROUP'S PLAN, made as its own launch makes it now, run here
    # inside the job -- its refusal is this launch's; nothing of it is
    # written by this send: its own launch, inside the job, plans and
    # writes it.
    first = _planned(calc, jobset, machine=machine, mode="direct", only=None,
                     side=None, time_s=None, trial_timeout_s=None, told=told,
                     group=numbers[0])
    preview = [r for r in first.shown() if r.status != "planned"]
    preview += [JobResult(f"group {g['number']} ({', '.join(g['stages'])})",
                          [], "takes",
                          said=(f"launched in this job when group "
                                f"{numbers[i]} has finished, taking what it "
                                f"builds on then"))
                for i, g in enumerate(groups[1:])]
    plan = LaunchPlan(base, mode, [])
    log = names.walked(GROUP_LOG)
    rec_path = record_path(base, names)
    # THE WALK: each group's launch, in order, the first that does not
    # finish ending it -- molbuilder in its own environment, entered by the
    # machine record's activation (:func:`_molbuilder_env_entry`), run from
    # the folder its package is in (`repo_root`), which the job's node must
    # see; the calculation by its full path; the job's address as its walk
    # knows it (`job-system.md` § 6.0, *The walk*).
    from .. import repo_root
    from ..joblist import here_id
    home = repo_root()
    enters = _molbuilder_env_entry(machine)
    # THE COMMAND'S ONE GRAMMAR (`identity.words_for`), run by molbuilder's
    # own python as a module.
    from ..identity import TASK, run_as, words_for
    steps = [(f"group {g['number']}", str(home), WalkCommand(
        " ".join([run_as('"$_mb_py"', "jobset", "launch"),
                  *words_for(TASK, groups=[g["number"]]), "--bundle",
                  shlex.quote(str(base)), "--mode", "direct", "--foreground",
                  "--yes", "--in-sequence", shlex.quote(names.stem),
                  "--in-job",
                  f'"${{{JOB_ID}:-{here_id("$(hostname)", "$$")}}}"'])),
         "", ())
        for g in groups]
    # EACH GROUP BUILDS ON THE ONE BEFORE IT: a group that failed stops the
    # groups after it (`job-system.md` § 6.0, *A sequence of groups*).
    script = _walk_script(names.stem, steps,
                          where=f"groups {words} in sequence, one job",
                          member_word="group", log=log,
                          needs=[None] + list(range(len(steps) - 1)),
                          enters=enters)
    sequence = {"name": names.stem, "groups": groups, "record": rec_path}
    # SENT AS ONE JOB (:func:`_send_as_one_job`); a header prep did not
    # write is a sequence never prepared as one job, said with its way.
    jobs = [jobset.job(st) for g in groups for st in g["stages"]]
    sub = _send_as_one_job(
        plan, gn=names, container=base, script=script, members=[],
        jobs=jobs, machine=machine, time_s=time_s, told=told, jobset=jobset,
        what=f"groups {words}",
        missing_header=(
            f"groups {words} go as one job, and prep wrote no header for "
            f"them ({names.walked(GROUP_HEADER)}) -- prepare them "
            f"as one job first:\n"
            + block(prep_sequence_lines(numbers, base=base))
            + "\n"),
        sequence=sequence, preview=preview)
    if sub.direct:
        rec = Record(groups=groups, mode="direct", command=sub.command,
                     placed_on=None, scheduler=None)
    else:
        plan.queue = _the_queue(jobs)
        rec = Record(
            groups=groups, mode="submit", command=sub.command,
            placed_on=_placed_on(sub.placement, sub.sent),
            scheduler={"kind": machine.kind.name,
                       "outputs_in": sub.outputs_in or "."})
    if mode != "ask":
        write_record(rec_path, rec, plan=plan.writes)
    plan.engine = jobset.engine
    return plan


def _plan_stage(calc, jobset: JobSet, *, machine, mode: str,
                only: Optional[str], time_s: Optional[int], told,
                cold: bool = False,
                from_attempt: Optional[str] = None, gather: bool = False, inside: Optional[Inside] = None
                ) -> LaunchPlan:
    """The stage door's plan -- a task's stage, or a benchmark's named
    trial: one submission.

    Before anything is written: where it runs and what it takes
    (:func:`_plan_member`; a trial, :func:`_plan_trial`); a run of points
    sent as the points' walk (:func:`_points_walk`); else a trial's cold
    start, the wrapper the line runs -- where
    the line is run, or asked about when a scheduler is here to ask -- and,
    for a scheduler, the one line (:func:`_sbatch_request`): the header
    prep wrote, sent to the queue it recorded.

    A ladder is launched ONE stage at a time, in every mode -- direct
    running stages in order would be local chaining.  ``jobset`` is the set
    launched -- the calculation's plan, or a benchmark's sweep -- and stays
    whole: what this launch SENDS is the jobs it names (``only``), and every
    question about another stage is asked of the whole plan
    (``calc``, A16).
    """
    base = Path(calc.base)
    named = [j for j in jobset.jobs if only is None or j.name == only]
    # The no-chain rule, AT THE SEAM: a guard only a surface applies is one
    # the next surface forgets.
    if jobset.kind == KIND_LADDER and len(named) > 1:
        raise SubmitError(
            "a task's launch sends one job -- a group, or one stage "
            "launched again -- and names which; with nothing named, `launch "
            "task` sends the group that can go:\n"
            + block(launch_lines(TASK, base=base))
            + "\n  Stages do not chain, in direct "
              "mode as much as submit: a stage that builds on another is "
              "launched after you have looked at the one it builds on.")

    # A BENCHMARK'S TRIAL fills no run of the task's ladder: no event
    # raised on it here (:attr:`LaunchPlan.calc`).
    plan = LaunchPlan(base, mode, [],
                      calc=calc if jobset.kind == KIND_LADDER else None)
    for job in named:
        m = (_plan_trial(jobset, base, job, mode=mode,
                         named=only is not None)
             if jobset.kind == KIND_SWEEP else
             _plan_member(calc, job, writes=plan.writes,
                          cold=cold, from_attempt=from_attempt,
                          gather=gather))
        if isinstance(m, JobResult):
            plan.skipped.append(m)             # a trial measured before
            continue
        if m.points is not None:
            # A RUN OF POINTS: its kind's walk, sent as one job.
            _send_walk(plan, _points_walk(plan, m, calc, mode=mode,
                                       inside=inside),
                       calc, machine=machine, time_s=time_s, told=told)
            continue
        if jobset.kind == KIND_SWEEP:
            # the cold gate rides the named-trial door too (user,
            # 2026-08-21) -- one rule, every launch path
            try:
                check_trial_starts_cold(m.read_from, job,
                                        engine=jobset.engine)
            except TrialNotCold as e:
                raise SubmitError(str(e)) from e
        run_name = m.names.run_script
        sbatch_name = m.names.header
        plan.reads += [_as_found(m.read_from / f, base)
                       for f in (job.script, run_name, sbatch_name)]
        if mode == "direct":
            # TOLD ITS CARD'S WALL, as a sent job is told its header's
            # (`running-a-job.md` § 3.6).
            plan.submissions.append(Submission(
                m.name, ["bash", run_name] + _counts_of(job.resources),
                m.run_dir, True, [m], ask_in=m.read_from,
                sent=_Sent(time=job.resources.time or None)))
            continue
        # The header is required where it is SENT -- or ASKED about, when
        # the machine has a scheduler to ask: a question about a file that
        # does not exist answers nothing.
        if (_needs_header(mode, machine)
                and not (m.read_from / sbatch_name).exists()):
            raise SubmitError(_no_sbatch(
                f"job {job.name!r}", sbatch_name, base=base, told=told,
                machine=machine,
                redo=(None if jobset.kind == KIND_SWEEP
                      else _redo(calc, job))))
        sent, placement, cmd, outputs_in = _sbatch_request(
            header=m.read_from / sbatch_name,
            placement=_placed_by_prep([job]),
            time_s=time_s, job_name=_scheduler_job_name(jobset, job.name),
            script=sbatch_name,
            run_args=_counts_of(job.resources),
            machine=machine)
        plan.submissions.append(Submission(
            m.name, cmd, m.run_dir, False, [m], placement=placement,
            sent=sent, ask_in=m.read_from, header=m.read_from / sbatch_name,
            machine=machine, outputs_in=outputs_in))
    return plan


__all__ = ["plan_launch", "ask_launch", "send_launch", "LaunchPlan",
           "Submission", "JobResult", "SubmitError"]
