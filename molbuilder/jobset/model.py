"""``job-set@2`` data model — the declarative description of a set of
related jobs that share a package (docs/execution/job-system.md).

Dataclasses + JSON (de)serialization + structural validation, and the
plan's own two doors to its file -- `JobSet.of(folder)` reads it, `write`
writes it (`architecture.md` A16).  NO scheduler, NO engine knowledge --
those live in the materialize / submit engines and the producers
respectively; an older plan's dated reading names what it meant from its
home, asked when such a plan is read.  Keeping this layer to the plan alone is what lets the bench
sweep and the SIESTA stage ladder share one execution core without either
knowing about the other.

Shared information is modeled in exactly two sanctioned channels:
  * ``JobSet.shared``  — static package files, identical for every job
    (pseudopotentials, geometry); copied into each job dir as real files.
  * ``WarmFile``       — *what this job would take from a run it continues*,
    with the source left OPEN, because the launch that takes it names it
    -- by default, or ``--from`` (`project-layout.md` § 1.6).
Nothing reaches across jobs outside these two.

**A JobSet has no edges**: whether a later stage should pick up an earlier
one cannot be settled without reviewing the earlier one's result, so no field
is allowed to settle it (`job-system.md` § 2, decision 6).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA = "molbuilder/job-set@2"

#: The file a JobSet is written to.  **A11: one spelling per name molbuilder
#: writes** -- one home, the catalogue's (`runfiles.WRITTEN`,
#: `job-contracts.md` § 2.2: every file molbuilder writes is a row there, and
#: a fixed name's owner takes it from the row).
from ..runfiles import JOBSET_FILE as FILENAME  # noqa: E402
from ..runfiles import JOB_REQUEST_FILE  # noqa: E402
from ..persist import (WRITTEN_BY, Family, KeyChange,  # noqa: E402
                       check_keys, written_by)
from ..template import item_history as _item_history  # noqa: E402

#: THE WAY ON FOR A PLAN THAT DOES NOT SERVE A VERB -- one an older
#: molbuilder prepared, lacking what launch sends, or one that does not read:
#: prep, which writes it, as a person types it (`identity.as_typed`).
from ..identity import as_typed as _as_typed  # noqa: E402
PREPARE_AGAIN = (f"prepare it again (`{_as_typed('jobset', 'prep')}`), "
                 f"which writes what launch sends")

def _jobs_as_now(jobs, _file):
    """Each job of a plan written before @2 under today's names, as 2.100.0's
    migration read it: its members, which a plan before 2.7.0 listed as its
    ``group``; its program, which a plan before 2.27.0 held in its
    resources."""
    for job in jobs if isinstance(jobs, list) else ():
        if not isinstance(job, dict):
            continue
        if isinstance(job.get("group"), list) and "members" not in job:
            job["members"] = job.pop("group")
        res = job.get("resources")
        if (isinstance(res, dict) and "program" in res
                and "program" not in job):
            job["program"] = res.pop("program")
    return jobs


def _runs_in_phases(file) -> bool:
    """Whether a plan's jobs run in phases -- a SIESTA vibration's, the
    one kind whose later stage took a phase over before 2.110.0."""
    return any(isinstance(job, dict) and job.get("phases")
               for job in file.get("jobs") or ())


def _relaxation_alone(_absent, _file) -> list:
    """What a later stage of a plan before 2.110.0 took over: the
    relaxation alone, a displacement sweep's, the one phase carried then
    (`siesta.vibration_phases.RELAX`, its name's home)."""
    from ..siesta.vibration_phases import RELAX
    return [RELAX]


def _holds_older_names(file) -> bool:
    return any(isinstance(job, dict)
               and (isinstance(job.get("group"), list)
                    or "program" in (job.get("resources") or {}))
               for job in file.get("jobs") or ())


#: WHAT A JOB OF A PLAN WRITTEN BEFORE @2 LEFT OUT, and what its absence
#: meant -- 2.100.0's migration's reading: none.
_ABSENT_BEFORE_2 = {
    "members": "a job prepared alone stated no members before 2026-10-07",
    "scratch_dir": "a prep before 2.22.0 kept no scratch folder",
    "phases": "a prep before 2.42.0 knew no run in phases",
    "program": "a prep before 2.27.0 named no program of its own",
}

#: WHAT THE PLAN'S READER DECLARES OF ITS FILE (`execution/job-contracts.md`
#: § 6.1b), read by the one door, `persist.by_key`: what each job came to
#: carry at @2 (2.101.0), what its prep resolved -- what launch acts on, so
#: a plan written before is prepared again; a job's keys an older plan
#: named otherwise or left out, as 2.100.0's migration read them; and the
#: keys a job no longer holds.
FAMILY = Family.of(
    SCHEMA, written_by_key=WRITTEN_BY, written_by_since="2.108.0",
    added={f"jobs[].{k}": 2 for k in ("group", "continues_from",
                                     "beside_deck", "point_folders")},
    acting_way={"launch": PREPARE_AGAIN},
    changes=(
        KeyChange(path="jobs", since=2, when=_holds_older_names,
                  held="a job's members were its group before 2.7.0, its "
                       "program in its resources before 2.27.0",
                  read=_jobs_as_now,
                  read_words="read as its members and its program"),
        *(KeyChange(path=f"jobs[].{key}", since=2, absent=True, held=held,
                    read=None, read_words="read as none")
          for key, held in _ABSENT_BEFORE_2.items()),
        # WHAT A LATER STAGE TAKES OVER, recorded since Refine Raman
        # (`engines/vibration-raman.md` § 3): before it, in a plan run in
        # phases, the relaxation alone -- a displacement sweep's later stage's,
        # the one phase carried; in any other plan, none, unsaid
        # (:data:`_JOB_OPTIONAL`).
        KeyChange(path="jobs[].carried", since="2.110.0", absent=True,
                  when=_runs_in_phases,
                  held="a later stage took over the relaxation alone, the "
                       "one phase carried before Refine Raman",
                  read=_relaxation_alone,
                  read_words="read as the relaxation alone")),
    retired={
        "jobs[].asked": "what a prep was asked, retired at 2.41.0: the "
                        "prepared-with record says it",
        "jobs[].written_at": "when a prep wrote it, retired at 2.42.0",
        "jobs[].resources.continue_retries":
            _item_history().retired["continue_retries"]["why"]})

#: The two kinds, each a name with ONE home.  `KIND_SWEEP` is exported
#: because a reader outside this module has to ask *is this a benchmark
#: sweep* -- `jobset.sweep_reader` does, to decide whether the Results
#: tab may offer the file.  A second spelling of `"sweep"` out there is a
#: second opinion about what a sweep is.
KIND_SWEEP = "sweep"
KIND_LADDER = "ladder"

_KINDS = (KIND_SWEEP, KIND_LADDER)


#: An engine config's spelling of a `Resources` field -- the exchange
#: vocabulary (`job-contracts.md` § 6.2): PySCF's ``threads`` is SIESTA's
#: ``omp_threads``, the cores one process runs on; ``gpu_count`` is the count
#: in ``gres``; a name missing here is the field's own.  Read by the run
#: card's assembly, the placement's check, `resolve`'s hand-over to the
#: deck writer and a benchmark trial's asked-against-ran -- one map, every
#: reader of the exchange names.
AS_RESOURCE = {
    "omp_threads": "cpus_per_task",
    "threads": "cpus_per_task",
    "gpu_count": "gres",
    "max_memory_mb": "max_memory_mb",
}

@dataclass
class Resources:
    """A per-job scheduler ask.  Every field is optional, and ``None``
    means **unstated** — which nothing fills in: prep and launch refuse a
    launch value stated nowhere (`architecture.md` § 5.2; user, 2026-10-02:
    *"explicit job config is the only way allowed"*).

    Field names are the EXCHANGE layer's (`job-contracts.md` § 6.2): the
    persisted files' -- ``job-set.json``, a benchmark result's knobs -- and
    the scheduler flags they become: ``mpi_np`` / ``cpus_per_task`` /
    ``time`` / ``mem`` / ``exclusive`` (NOT ``omp`` / ``walltime``); a run
    card's ``omp_threads`` is mapped onto them by :data:`AS_RESOURCE`.  ``domain`` is a
    probed domain name (`configuration.md` § 5) the submit engine
    resolves to ``-p``/``-q``; ``gres`` is SLURM's GPU ask, a count
    (``"gpu:1"``; no card -- `scheduler.md` R2a) or None.

    **Seven fields here become no scheduler flag at all, and that is not an
    oversight** (job-contracts.md § 6.2, its riders): ``wall_slack``, for
    one, is baked into the run wrapper at prep (running-a-job.md § 3.6) and
    never reaches an ``sbatch`` line.  They ride this class because this is
    the road every *"field the deck never carries"* already rides
    (engines/stages.md § 5); the alternative was a second, hand-maintained
    road from a job to its wrapper.  Written here as well as in § 6.2
    because a field sitting in a class called *a per-job scheduler ask* is
    otherwise an invitation to render it into a directive.  **Do not emit
    one as a directive.**
    """
    domain:        Optional[str]   = None
    time:          Optional[str]   = None    # SLURM -t (D-HH:MM:SS)
    exclusive:     Optional[bool]  = None
    mem:           Optional[str]   = None    # SLURM --mem (e.g. "120G", "0")
    gres:          Optional[str]   = None    # SLURM --gres, a count: "gpu:1"
    #: Whether a GPU ask carries ``--gres-flags=enforce-binding`` -- the
    #: job's cores on the socket its GPUs sit on (`execution/gpu.md` G9).
    #: ``None`` is the rule, and the rule is that it does; ``False`` arrives
    #: from the description's ``allocation.gpu_binding``, which turns it off
    #: for the calculation, its benchmark and its runs alike.
    gpu_binding:   Optional[bool]  = None
    #: Whether this run uses a GPU -- the ANSWER, carried rather than
    #: re-derived.  `read_by = ["wrapper"]` on the catalogue item says the
    #: wrapper depends on it (`engines/template.md` § 6.1).  `resolve` sets it on every job
    #: from the job's own values; :func:`gpu_request` reads it, with the
    #: count, for every reader.
    use_gpu:       Optional[bool] = field(default=None, metadata={"axis": "rider"})
    mpi_np:        Optional[int]   = None    # SLURM -n (MPI ranks)
    cpus_per_task: Optional[int]   = None    # SLURM -c (OMP cores/rank); == SiestaConfig.omp_threads
    #: THE WALL SLACK, seconds -- how long before its wall the engine stops
    #: itself (`running-a-job.md` § 3.6); the catalogue's `wall_slack`:
    #: baked into the wrapper, no scheduler flag.
    wall_slack: Optional[int] = field(default=None, metadata={"axis": "rider"})
    #: WHEN this calculation should say something -- also not a SLURM flag,
    #: and here for the reason the paragraph above gives: this is the road a
    #: field takes from a job to its wrapper, and the alternative is a second
    #: hand-maintained one.  Set from `job-request.json`'s `notify` block at prep
    #: (`execution/run-reports.md` § 3.0).
    #:
    #: WHERE to send it is deliberately absent: the destination and its
    #: credential are the user's own file on the machine that runs the job,
    #: because a description travels and a token must not travel with it.
    notify_on_scf:      Optional[bool] = field(default=None, metadata={"axis": "rider"})
    notify_every_hours: Optional[float] = field(default=None, metadata={"axis": "rider"})
    #: WHICH channels, by NAME -- the only part of "where" that may ride
    #: here, and it rides for the same reason the two above do.  A name is a
    #: label the person chose on the machine that runs the job; the address
    #: and the key it resolves to stay in that machine's own file.
    #:
    #: ``None`` is unset: no flag is rendered and the monitor sends
    #: nothing.  ``("*",)`` is every channel that machine has, and an empty
    #: tuple is none at all (`run-reports.md` 3.0).
    notify_channels: Optional[Tuple[str, ...]] = field(default=None, metadata={"axis": "rider"})

    #: WHAT each report carries beyond the name (`job-request.md` § 3.5).  `None`
    #: is every field the monitor could determine; `()` is the summary line
    #: alone.  Baked into the monitor's command line at `prep`, like the
    #: cadence and the channel names -- so a running job's format cannot
    #: change under it because `job-request.json` was edited while it queued.
    notify_report: Optional[Tuple[str, ...]] = field(default=None, metadata={"axis": "rider"})
    max_memory_mb:    Optional[int] = None   # NOT a SLURM flag either -- `ulimit -v`
    #  ^ a MACHINE fact (how much memory one rank may take on this node), so
    #  it belongs to the allocation: carried on it, no call site building a
    #  wrapper can forget it (generator.md § 5).

    def __post_init__(self) -> None:
        """``time`` and ``mem`` hold the RECORD's spelling, always, and a
        sequence field holds its own type.

        The two fields are documented above as SLURM's own -- ``-t`` takes
        ``D-HH:MM:SS``, ``--mem`` takes ``80G`` -- while a person says
        ``4h`` and ``80GB``.  Normalising HERE rather than at each caller is
        the point: this class is reached by the CLI's ``--time``/``--mem``,
        by ``execution``, by `prep`'s fold of
        ``task.json``'s allocation, and by `from_dict` over a job-set file
        somebody edited -- four roads, and the fix that patched one of them
        would leave three.  A type that enforces its own invariant cannot
        be reached down a road that forgot.

        *This is the whole of the 2026-08-24 failure: `prep` copied the
        browser's ``"4h"`` into this field, `sbatch` was handed ``-t 4h``,
        and SLURM refused the tool's own written value.*
        """
        from ..scheduler.quantities import (canonical_gres, canonical_mem,
                                            canonical_time)
        if self.time:
            self.time = canonical_time(self.time)
        if self.mem:
            self.mem = canonical_mem(self.mem)
        # AND A GPU ASK, which reaches `sbatch --gres` as it stands here: a
        # count, `gpu:N` (`scheduler.md` R2a).
        if self.gres:
            self.gres = canonical_gres(self.gres)
        # A TUPLE OUT, A TUPLE BACK.  `to_dict` is `asdict`, so a job-set
        # file stores the names as a JSON array and `from_dict` hands them
        # back as a LIST -- and a list never equals the tuple it was written
        # from.
        #
        # Normalising HERE for the reason the paragraph above gives -- four
        # roads reach this class, and a fix at one of them leaves three.
        if self.notify_channels is not None:
            self.notify_channels = tuple(self.notify_channels)
        if self.notify_report is not None:
            self.notify_report = tuple(self.notify_report)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]], *,
                  where: str = "resources") -> "Resources":
        """A key this class does not know is SAID, never dropped quietly --
        and REFUSED to an acting verb (`job-contracts.md` § 6.1b): a launch
        never sends a plan past an ask it cannot read.

        A hand-edited ``job-set.json`` saying ``"memory": "256G"`` or
        ``"walltime": "4h"`` -- both plausible, neither a field name -- would
        otherwise lose the ask with no complaint.
        """
        d = d or {}
        known = {f.name for f in dataclasses.fields(cls)}
        check_keys(where, d, sorted(known), needed=(), way=PREPARE_AGAIN)
        return cls(**{k: v for k, v in d.items() if k in known})


class GpuRequestError(ValueError):
    """A GPU request that cannot be sent: a run on the GPU stating no count,
    or a count stated for a run that does not use the GPU
    (`execution/gpu.md` G5)."""


#: `gpu.md` G5, both halves -- each says where the two facts are stated.
_GPU_NO_COUNT = (
    "this run uses a GPU (`use_gpu` -- its run card, else the catalogue's "
    "default) and states no GPU count.  Write it on the run card -- "
    f"\"execution\": {{\"gpu_count\": N}} in {JOB_REQUEST_FILE}, the "
    "calculation's or this stage's -- "
    "or say it on the prep: --gpus N.")
_GPU_NOT_USED = (
    "this run asks for {count} GPU(s) and does not use the GPU (`use_gpu` is "
    "off -- its run card, else the catalogue's default): its deck runs on "
    "the CPU, so "
    "the GPUs would be held and never used.  Set `use_gpu` on the run card "
    "to run it on the GPU, or remove the count -- `gpu_count` on the run "
    "card, or --gpus on the prep.")


@dataclass(frozen=True)
class GpuRequest:
    """Whether a run uses a GPU, and how many it asks for -- one answer, and
    a consistent one by construction (`execution/gpu.md` § 1.1, G5).

    The two facts are stated in different places -- ``use_gpu`` on the run
    card or in the template, the count on the run card or as ``--gpus`` --
    so they can disagree, and each disagreement is refused here: a run on
    the GPU with no count, and a count for a run on the CPU, which would
    hold devices its deck never uses.
    """
    uses: bool = False
    count: Optional[int] = None

    def __post_init__(self) -> None:
        if self.uses and self.count is None:
            raise GpuRequestError(_GPU_NO_COUNT)
        if self.count is not None and not self.uses:
            raise GpuRequestError(_GPU_NOT_USED.format(count=self.count))

    @property
    def gres(self) -> Optional[str]:
        """What ``--gres`` carries: ``gpu:<count>`` -- a count, never a card
        (`scheduler.md` R2a) -- or ``None`` for a run on the CPU; spelled by
        the dialect's door."""
        from ..scheduler.quantities import canonical_gres
        return canonical_gres(str(self.count)) if self.uses else None


#: THE FIELDS THE DOOR READS TOGETHER -- a reader comparing a job's
#: request field by field compares these as the door's one answer.
GPU_FIELDS = ("use_gpu", "gres")


def gpu_request(resources) -> GpuRequest:
    """**Does this job use a GPU, and how many does it ask for** -- the one
    door every reader asks (`execution/architecture.md` § 3.2): the header,
    the run script, prep's placement and its queue list, a benchmark's
    trials, their shelves and their report, the Task setup card.

    Read off the job's ``Resources``: ``use_gpu`` as `resolve` carries it
    from the job's own values -- what its deck renders -- and the count in
    ``gres``.  An unstated ``use_gpu`` is the item's default, no GPU
    (`gpu.md` § 1.1).  Raises :class:`GpuRequestError` when the two
    disagree; prep asks, of the job its stage resolves to, before anything
    is written (`prep.plan_stage`), so a job it wrote never does.
    """
    from ..scheduler.quantities import parse_gres_flag
    gres = getattr(resources, "gres", None)
    return GpuRequest(
        uses=bool(getattr(resources, "use_gpu", None)),
        count=None if gres in (None, "") else parse_gres_flag(gres))


@dataclass
class WarmFile:
    """One file this job continues **from**, and what makes it safe to take.

    **Not an edge.**  An edge -- *take X from job Y* -- is only answerable
    once you have decided who Y is.  Stages do not chain
    (`project-layout.md` § 1.6), so at produce time nobody knows: the run a
    stage continues from is named at its launch, by a person who has just
    looked at it, and it may be any finished attempt -- ``02_medium/run-1``,
    ``01_coarse/run-0``, or an earlier attempt of this same stage (§ 2.3.4's
    *"a redo is the same instruction"*).  So what a job can state in advance is
    **its own half**: which files it would take, and the condition on each.

    ``requires_same`` names a key both jobs must agree on for this file to
    mean anything -- looked up in :attr:`Job.traits`, compared as opaque
    strings.  ``.CG`` is the whole reason it exists: *"a CG state is
    meaningless to a Broyden stage, so blindly carrying it would corrupt the
    restart"* (`job-system.md` § 4.1).  ``None`` is unconditional.

    **Why the framework never spells the rule.**  `run-identity.md` § 4 rule 1
    puts the warm group in *the engine's* contract -- *"a new engine that
    cannot fill this in is a new engine whose restart behaviour nobody has
    thought about yet"* -- and rule 4 records what the alternative cost:
    *"the set used to be three suffixes written into the producer, which meant
    a TranSIESTA ladder could not express its `.TSHS` dependency without
    changing molbuilder's code."*  This class is the declaration those rules
    ask for; `jobset` compares two strings and knows nothing else.
    """
    name:          str
    requires_same: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"name": self.name}
        # ABSENT, not null, when the file is unconditional -- the same reading
        # `checkpointing.md` S3 asks for elsewhere: a key that is missing and a
        # key that is null are different claims to anything testing for it.
        if self.requires_same:
            d["requires_same"] = self.requires_same
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any], *,
                  where: str = "warm file") -> "WarmFile":
        """A key this class does not know is said, and refused acting, as
        :meth:`Resources.from_dict` says one, and a file with no ``name``
        does not read -- ``where`` naming the plan and the job."""
        check_keys(where, d, ("name", "requires_same"), needed=("name",),
                   way=PREPARE_AGAIN)
        return cls(name=d["name"], requires_same=d.get("requires_same"))



@dataclass
class Job:
    """One unit of work.  ``name`` is unique within the set and becomes the
    job directory (``bench-<name>/``) and the SLURM ``-J`` name.  ``script``
    is the per-job input filename (e.g. the rendered ``.fdf``).

    **A Job names no run as its source and no job as its dependency** -- its
    ``members`` names the stages it shares one queue wait with, never a file.
    What a job declares is ``warm``: *what would this job take from a run it
    continues, whichever run that turns out to be* (see :class:`WarmFile`),
    and ``continues_from``: *the stage whose run that is by default*, as its
    prep resolved the description.  Its launch names the run -- that
    stage's newest, finished, or one named with ``--from`` -- because a
    produce-time edge to a run cannot.  ``traits`` are the opaque per-job
    values a ``WarmFile.requires_same`` is compared against; SIESTA puts its
    optimizer there.
    """
    name:       str
    script:     str
    resources:  Resources       = field(default_factory=Resources)
    warm:       List[WarmFile]  = field(default_factory=list)
    traits:     Dict[str, str]  = field(default_factory=dict)
    #: A TRIAL's sweep coordinate, as data (`job-contracts.md` § 6.3: the
    #: name is an identifier, never a parser target -- what varied travels
    #: here).  ``{}`` for a rung.  `summarize` reads
    #: it to table value coordinates and to carry the winner's value pins
    #: into the benchmark's report (`generator.md` § 4.3a).
    point:      Dict[str, Any]  = field(default_factory=dict)
    #: THE BUNDLE OF THIS JOB'S KIND'S STEPS AND PLUGIN, where it has one: a
    #: SIESTA vibration's ``mb_vibration.pyz``, whose steps plan and record
    #: each call and whose plugin writes the result, in the same job
    #: (`engines/vibration.md` § 5.5).  The deck's own statement, copied by
    #: `prep` from its spec (`DeckSpec.finish`); ``None`` for a job whose
    #: engine writes its result.
    finish:     Optional[str]   = None
    #: WHETHER A RE-RUN OF THIS JOB CONTINUES from what the last one left --
    #: the rung's kind's one section-level fact in its warm-files
    #: (`job-contracts.md` § 4.2a), read by `prep` and baked into the
    #: wrapper, which says a launch again of a run that cannot resume
    #: repeats it from its first step (`running-a-job.md` § 3.5).  False for
    #: a PySCF vibration; a SIESTA vibration prepared before 2.116.0 states
    #: false too, which launch refuses (`calculation.Calculation.
    #: older_prep`, :attr:`not_continuing_words`).
    resumes:    bool            = True
    #: THE FOLDER OF THE RUN'S OWN the engine's scratch lives in -- a device
    #: run's ``tsgf/`` (`engines/transport.md` § 2a.11), the vocabulary's
    #: ``scratch_dir`` on the rung that writes it; opened with every run of
    #: the stage (`materialize.open_scratch`).  ``None``: no scratch folder.
    scratch_dir: Optional[str]  = None
    #: WHERE IT WAS PLACED: a run prepared for a queue -- the queue its
    #: request was placed on at prep (``domain``, ``partition``, ``qos``,
    #: bound on the target's record) and where each value came from
    #: (``from``: ``flag``, ``run card`` or ``allocation``, per field;
    #: `scheduler.md` § 5.1) -- what its header renders and launch sends to.
    #: ``None`` with no queue: a trial, a machine with no scheduler.
    placement:  Optional[Dict[str, Any]] = None
    #: THE MEMBERS OF THE JOB IT WAS PREPARED IN: the stages that share one
    #: job -- its group's members in the description (`engines/stages.md`
    #: § 2), in ladder order, this one among them (`project-layout.md`
    #: § 1.6.6); ``None`` for a group of one.
    members:    Optional[List[str]] = None
    #: THE PHASES OF A RUN OF POINTS, in the order the run walks them -- a
    #: SIESTA vibration stage's calls as its prep switched them on
    #: (`siesta.vibration_phases.PHASES`; `engines/vibration-siesta-run.md`):
    #: what launch opens and walks, and what the run's own python follows.
    #: ``None`` for a stage that runs as one call.
    phases:     Optional[List[str]] = None
    #: WHICH PROGRAM THE JOB RUNS -- what it computes, so the job's and
    #: never a resource: ``None`` is the engine's own (``siesta`` for a
    #: ``.fdf``); a transport ladder's transmission is ``tbtrans``
    #: (`engines/transport.md` § 6.1b).  The wrapper is told it.
    program:    Optional[str] = None
    #: THE PHASES IT TAKES OVER from the stage it continues from, by name,
    #: as its prep resolved them (`siesta.vibration_phases.carried_phases`,
    #: the kind table's ``carried``): a displacement sweep's later stage the
    #: relaxation, a *Refine Raman* stage the force constants too
    #: (`engines/vibration.md` § 5.9, `engines/vibration-raman.md` § 3) -- what
    #: its kind's declaration asks of each point it would take over
    #: (`points.PointsOf.carried`).  ``None`` for a stage of no run in phases.
    carried:    Optional[List[str]] = None
    #: THE RELEASE OF MOLBUILDER THAT PREPARED THIS JOB, stamped in its row
    #: by the prep that wrote the row (`persist.release`) and kept as it was
    #: by a prep of another group, as the row is (`job-system.md` § 3.1).
    #: ``None`` -- a row an older molbuilder prepared -- is read only by its
    #: presence, by the one door (`calculation.Calculation.older_prep`),
    #: never compared with a release.
    prepared_by: Optional[str] = None
    #: THE STAGE ITS FIRST LAUNCH CONTINUES FROM BY DEFAULT, as its prep
    #: resolved the description (`ladder.stage_before`: an independent
    #: stage's stage before it, unless it starts clean; a displacement
    #: sweep's later stage, its first) -- what that launch, and every page
    #: that says what it will take, reads (`continuation.source_stage`),
    #: never the description again (`job-system.md` § 3).  ``None``: it
    #: builds on no stage's run -- the first stage, one that starts clean, a
    #: linked stage that continues from none, a rung whose inputs its kind
    #: gathers (`ladder.inputs_of`), a benchmark's trial.
    continues_from: Optional[str] = None
    #: THE GROUP IT WAS PREPARED IN, by its number (`job-request.md` § 3.3)
    #: -- with :attr:`members`, the job prep formed: what launch sends and
    #: `status` shows, never the job request again (`job-system.md` § 3).
    #: ``None`` for a benchmark's trial.
    group: Optional[int] = None
    #: THE FILES THAT TRAVEL BESIDE ITS DECK, by name, as its prep listed
    #: them (`runfiles.beside_the_deck`: the catalogue's travelling rows by
    #: the stage's names, then the bundle of its kind's steps) -- what every launch brings into
    #: a run with the deck (`materialize.bring_files`), never worked out
    #: again (`job-system.md` § 3).
    #: ``None`` for a job an older molbuilder prepared, which states none.
    beside_deck: Optional[List[str]] = field(default_factory=list)
    #: A TRANSPORT RUNG'S POINTS, by their folders (`transport.stages.
    #: Point.rel`: ``f001/v0.2``), in the listing order -- what launch
    #: opens and walks, and every reader of its runs' points reads, never
    #: the description's frames and voltages again (`job-system.md` § 3;
    #: `engines/transport.md` § 2a.11).  ``None`` for a rung that runs
    #: once and every other kind's stage (a SIESTA vibration's calls are
    #: its :attr:`phases`').
    point_folders: Optional[List[str]] = None

    @property
    def relaunch_continues(self) -> bool:
        """Whether this stage, launched again warm, continues from its own
        latest run -- its kind resumes (:attr:`resumes`) and it takes
        something from a run (:attr:`warm`; a stage set ``restart: clean``
        takes nothing).  One that does not runs again from its deck alone,
        as a cold launch does (`job-system.md` § 5.4, *A stage launched
        again*)."""
        return self.resumes and bool(self.warm)

    def to_dict(self) -> Dict[str, Any]:
        # EVERY KEY, EVERY JOB (`job-contracts.md` § 6.1): `point` empty for
        # a job that is no trial, `finish`, `placement`, `members`, `phases`
        # and `continues_from` null where there is none, `resumes`
        # true or false.
        return {
            "name": self.name,
            "script": self.script,
            "resources": self.resources.to_dict(),
            "warm": [w.to_dict() for w in self.warm],
            "traits": dict(self.traits),
            "point": dict(self.point),
            "finish": self.finish,
            "resumes": bool(self.resumes),
            "scratch_dir": self.scratch_dir,
            "placement": ({k: (dict(v) if isinstance(v, dict) else v)
                           for k, v in self.placement.items()}
                          if self.placement is not None else None),
            "group": self.group,
            "members": (list(self.members) if self.members is not None
                        else None),
            "phases": (list(self.phases) if self.phases is not None
                       else None),
            "carried": (list(self.carried) if self.carried is not None
                        else None),
            "prepared_by": self.prepared_by,
            "program": self.program,
            "continues_from": self.continues_from,
            # NOT STATED -- a job an older molbuilder prepared, kept in a
            # plan prep writes current (`job-contracts.md` § 6.1b); launch
            # refuses it (`materialize.prepare_attempt`).
            "beside_deck": (list(self.beside_deck)
                            if self.beside_deck is not None else None),
            "point_folders": (list(self.point_folders)
                              if self.point_folders is not None else None),
        }

    @property
    def an_older_prep(self) -> bool:
        """WHETHER AN OLDER MOLBUILDER PREPARED IT -- its row states no files
        beside its deck, which every prep since 2.101.0 writes
        (:attr:`beside_deck`, ``null`` in a plan prep wrote since): a prep
        of another group keeps it as it was, and launch refuses to launch
        it in :attr:`older_prep_words` (`job-contracts.md` § 6.1b,
        *Refused at acting*) -- one of the two cases the one door says
        (`calculation.Calculation.older_prep`)."""
        return self.beside_deck is None

    @property
    def older_prep_words(self) -> str:
        """THE SENTENCE FOR A JOB A MOLBUILDER BEFORE 2.101.0 PREPARED
        (:attr:`an_older_prep`), given by the one door
        (`calculation.Calculation.older_prep`) -- said by launch's refusal,
        by status, as a stage's wait never launched and as a launched
        group's failed, pending or finished-with-something-to-pick step,
        each with its prep's line after it, and by Task setup's *Continues
        from*."""
        return (f"`{self.name}` was prepared by a molbuilder before 2.101.0, "
                f"whose plan states no files beside its deck: "
                f"{PREPARE_AGAIN}")

    @property
    def not_continuing_words(self) -> str:
        """THE SENTENCE FOR A JOB AN OLDER MOLBUILDER PREPARED SAYING A RE-RUN
        OF IT DOES NOT CONTINUE where its kind now does (:attr:`resumes`; a
        SIESTA vibration before 2.116.0), given by the one door
        (`calculation.Calculation.older_prep`) and said where
        :attr:`older_prep_words` is."""
        return (f"`{self.name}` was prepared by an older molbuilder, whose job "
                f"does not continue a stopped run of it as this molbuilder "
                f"does: {PREPARE_AGAIN}")

    @property
    def not_writing_words(self) -> str:
        """THE SENTENCE FOR A JOB AN OLDER MOLBUILDER PREPARED, OF A PAIR
        THAT DECLARES PLUGINS OF ITS OWN, whose copied code does not write
        its run's result as it goes (:attr:`prepared_by` ``None``;
        `engines/vibration-siesta-run.md` § 8, *A run whose job still runs
        older code*), given by the one door
        (`calculation.Calculation.older_prep`) and said where
        :attr:`older_prep_words` is."""
        return (f"`{self.name}` was prepared by an older molbuilder, whose job "
                f"does not write its result as it goes, as this molbuilder "
                f"does: {PREPARE_AGAIN}")

    @classmethod
    def from_dict(cls, d: Dict[str, Any], *, label: str = "") -> "Job":
        # A sweep holds six of these; a refusal that does not say WHICH one
        # is a refusal you have to bisect a file to act on.  EVERY KEY,
        # EVERY JOB: one missing, or one this class does not know, is a
        # file that does not read -- said naming the file, ``label``
        # (`persist.file_label`), and the job.
        whose = f"{label}: " if label else ""
        check_keys(f"{whose}job {d.get('name', '?')!r}", d, JOB_KEYS,
                   needed=_JOB_NEEDED, way=PREPARE_AGAIN)
        res = None
        if d.get("resources") is not None:
            # ITS REFUSAL NAMES THE FILE AND THE JOB already (``where``).
            res = Resources.from_dict(
                d["resources"],
                where=f"{whose}job {d.get('name', '?')!r}'s resources")

        def text(key):
            return str(d[key]) if d.get(key) is not None else None

        def names(key):
            return ([str(n) for n in d[key]] if d.get(key) is not None
                    else None)
        return cls(
            name=d.get("name"),
            script=d.get("script"),
            resources=res,
            warm=_warm_of(d, whose),
            traits=dict(d.get("traits") or {}),
            point=dict(d.get("point") or {}),
            finish=text("finish"),
            resumes=bool(d.get("resumes")),
            scratch_dir=(str(d["scratch_dir"]) if d.get("scratch_dir")
                         else None),
            placement=(dict(d["placement"]) if d.get("placement") is not None
                       else None),
            members=names("members"),
            phases=names("phases"),
            carried=names("carried"),
            prepared_by=text("prepared_by"),
            program=text("program"),
            continues_from=text("continues_from"),
            group=(int(d["group"]) if d.get("group") is not None else None),
            beside_deck=names("beside_deck"),
            point_folders=names("point_folders"),
        )


#: The trait a warm file may be conditioned on, spelled ONCE.
#:
#: It is a string in three places that must agree -- each engine's ``traits_for``
#: producer and every ``requires_same`` row of a ``warm-files.toml`` -- and a
#: typo on any of them reads as *"the optimizers disagree"*, which withholds
#: the file silently rather than failing.  The rules files are data and say it
#: for themselves; this is the one Python spelling, and it lives beside
#: :func:`warm_carry` because that is the only place the comparison happens.
OPTIMIZER_TRAIT = "optimizer"


def warm_for(engine: str, label: str, eff, kind: str,
             base=None) -> List[WarmFile]:
    """What a stage with this resolved config (``eff``) takes from a run it
    continues: the declaration (:func:`warm_declaration`), gated on the stage
    continuing -- ``restart`` the one field that says so (`run-identity.md`
    § 4 rule 2, ``identity.continues``), which gates the deck's own reads
    too, so files placed for a ``clean`` stage would sit unread.  Every
    engine's, by its name (A18): the rows are its warm-files table's."""
    from ..identity import continues
    return warm_declaration(engine, label, kind, base) if continues(eff) else []


def warm_declaration(engine: str, label: str, kind: Optional[str] = None,
                     base=None) -> List[WarmFile]:
    """What a run of ``kind`` would take from a run it continues -- the warm
    list's carry rows (`warmfiles.warm_list`), each file named by the run's
    ``label`` through the one composer (`runfiles.compose`), the list's own
    suffixes the vocabulary it is handed -- a calculation's own copy may
    name a file no table of the catalogue declares -- a job's ``warm``.  The
    one declaration every engine's stages hand their jobs; :func:`warm_carry`
    interprets it."""
    from ..runfiles import compose
    from ..warmfiles import warm_list
    in_effect = warm_list(engine, kind, base)
    return [WarmFile(compose(label, r.suffix, roles=in_effect.suffixes),
                     requires_same=r.requires_same)
            for r in in_effect.carry_rules]


def warm_carry(job: "Job", source: Optional["Job"]) -> List[str]:
    """What ``job`` takes from ``source`` — the pair's answer, not an edge's.

    `job-contracts.md` § 4.2a states the rule as three rows, and only the
    third needs two stages:

    | `.XV` | the relaxed coordinates | while the stage continues, unless the list in effect withholds it |
    | `.DM` | the converged density | the same as `.XV` |
    | `.CG` | the optimiser's own history | the same, and **only if both stages use the same optimiser** |

    A stage whose ``restart`` is ``clean`` declares none of them.  A
    producer states rows one and two on the job itself — they are properties
    of the destination alone — and row three as a :class:`WarmFile` condition.
    **This function is the only place the third is evaluated**, because it is
    the only place both stages are known: the launch names the source -- by
    default, or ``--from`` -- and it need not be the ladder's next-door
    neighbour — continuing `tight`
    from `01_coarse` skips `medium` entirely, and comparing `tight` against
    `medium` would then answer a question nobody asked.

    ``source is None`` (an attempt this JobSet cannot place — a hand-made path,
    or one naming a stage that is not here) drops **every** conditional file.
    Unverified is not the same as satisfied, and the direction of the mistake
    is not symmetric: a `.CG` wrongly withheld costs some optimizer steps; a
    `.CG` wrongly carried *"would corrupt the restart"* (`job-system.md` § 4.1)
    and the run still reports success.

    It lives here, beside the declaration it reads, rather than in the engine
    that lays the files down: it touches no filesystem and names no suffix,
    which is exactly the line this module holds.
    """
    out: List[str] = []
    for w in job.warm:
        if w.requires_same:
            if source is None:
                continue
            mine = job.traits.get(w.requires_same)
            theirs = source.traits.get(w.requires_same)
            # `mine is None` cannot happen through `validate()`, which refuses
            # a condition on a trait the job lacks; the guard is here because
            # `None == None` would otherwise read as agreement between two
            # jobs that have each said nothing.
            if mine is None or mine != theirs:
                continue
        out.append(w.name)
    return out


#: Every key a job in `job-set.json` carries, always (`job-contracts.md`
#: § 6.1) -- its writer's own (:meth:`Job.to_dict`), which the reader checks
#: a job against.
JOB_KEYS = tuple(Job(name="", script="").to_dict())
#: A JOB'S KEYS AN OLDER PLAN LEAVES OUT, meaning none: what a stage takes
#: over, which only a run in phases records (one in phases reads it by
#: :data:`FAMILY`'s dated row); and which release prepared it, which a row an
#: older molbuilder prepared holds none of -- read by its presence alone
#: (`job-contracts.md` § 6.1b's table of keys), never declared in ``added``.
_JOB_OPTIONAL = ("carried", "prepared_by")
#: WHAT EVERY JOB OF EVERY VERSION STATES -- the keys added since are the
#: plan's family's (:data:`FAMILY`), said where an older plan lacks them.
_JOB_NEEDED = tuple(k for k in JOB_KEYS
                    if f"jobs[].{k}" not in FAMILY.added
                    and k not in _JOB_OPTIONAL)


def _warm_of(d: Dict[str, Any], whose: str = "") -> "List[WarmFile]":
    """A job's warm files, read -- each note and refusal naming the plan
    (``whose``, its file's label and ``": "``) and the job."""
    where = f"{whose}job {d.get('name', '?')!r}'s warm file"
    return [WarmFile.from_dict(w, where=where) for w in d.get("warm") or ()]


@dataclass
class JobSet:
    """A set of related jobs sharing a static package.  ``kind`` is
    ``"sweep"`` (the benchmark's independent points) or ``"ladder"`` (the
    SIESTA stage relaxation).  **Both are sets of independent jobs**; the kind
    says how the directories are named and whether a PERSON should take them in
    order, never whether one job waits for another -- neither does.  ``shared``
    are package files copied into every job directory."""
    name:   str
    engine: str
    kind:   str
    shared: List[str]   = field(default_factory=list)
    jobs:   List[Job]   = field(default_factory=list)

    # ----- persistence (job-set@2) ----------------------------------- #

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SCHEMA,
            **written_by(),
            "name": self.name,
            "engine": self.engine,
            "kind": self.kind,
            "shared": list(self.shared),
            "jobs": [j.to_dict() for j in self.jobs],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any], *,
                  label: str = FILENAME) -> "JobSet":
        # READ BY KEY, its version any (`job-contracts.md` § 6.1b): a key
        # an older plan does not state is said, its field unset -- what
        # launch, acting, refuses.  ``label`` names it in what is said.
        from ..persist import by_key
        d = by_key(d, FAMILY, label=label)
        # THE RELEASE THAT WROTE IT is no key a plan needs: one written
        # before 2.108.0 states none (`job-contracts.md` § 6.1b).
        check_keys(label, d, JOBSET_KEYS,
                   needed=[k for k in JOBSET_KEYS if k != WRITTEN_BY],
                   way=PREPARE_AGAIN)
        jobs = [Job.from_dict(j, label=label) for j in d.get("jobs") or ()]
        return cls(
            name=d.get("name"),
            engine=d.get("engine"),
            kind=d.get("kind"),
            shared=list(d.get("shared") or ()),
            jobs=jobs,
        )

    def write(self, folder, *, plan=None) -> Path:
        """Persist to the folder's ``job-set.json`` -- the bundle's plan,
        carried host->target (the exchange vocabulary, `job-contracts.md`
        § 6.2; the persisted-artifacts registry is that document's § 6), at
        the path the owner forms (:meth:`path_of`, A16).  Pretty JSON so a
        human can read/diff the plan in the bundle.  ``plan``
        (`jobset.planned.Plan`) receives it instead of the disk."""
        from ..persist import write_json
        return write_json(self.path_of(folder), self.to_dict(), plan=plan)

    @staticmethod
    def path_of(folder) -> Path:
        """``<folder>/job-set.json`` -- for its writer and its door
        (`architecture.md` A16): the ground floor's join of the plan's name
        to a folder (`calcdirs.plan_path`)."""
        from ..calcdirs import plan_path
        return plan_path(folder)

    @classmethod
    def of(cls, folder, *, plan=None) -> "Optional[JobSet]":
        """THE PLAN'S DOOR (`architecture.md` § 3.2, A16): the folder's
        ``job-set.json`` -- the root's ladder, or a sweep's in its bench
        container -- read back by key (:meth:`from_dict`), or ``None`` when
        the folder holds none.  As it lies on disk, or as ``plan``
        (`jobset.planned.Plan`) leaves it: what a prep planned into it
        before writing.  Its notes name it (`persist.file_label`); one that
        does not read -- another schema, a job missing a key every plan
        states -- is refused naming it and prep, which writes it
        (`persist.RecordUnreadable`)."""
        from ..persist import (ActingRefused, RecordUnreadable, file_label,
                               named_once)
        from .planned import Plan
        path = cls.path_of(folder)
        # THE FOLDER AS IT WILL BE: an empty plan is the disk (`planned`).
        held = plan if plan is not None else Plan()
        if not held.is_file(path):
            return None
        label = file_label(path)
        try:
            return cls.from_dict(held.read_object(path), label=label)
        except ActingRefused:
            raise
        except ValueError as exc:
            raise RecordUnreadable(
                f"{named_once(label, exc).rstrip('.')} -- {PREPARE_AGAIN}"
            ) from None

    def job(self, stage: str) -> "Optional[Job]":
        """The job ``stage`` is prepared as -- matched as every reader
        matches a stage's name (`identity.stage_key`) -- or ``None``."""
        from ..identity import stage_key
        key = stage_key(stage)
        return next((j for j in self.jobs if stage_key(j.name) == key), None)

    # ----- the groups prep formed (`job-system.md` § 3) -------------- #

    def groups(self) -> List[Tuple[int, List[str]]]:
        """THE GROUPS PREP FORMED, in the plan's order -- ``(number,
        members)``: the job request's groups as each prep left them, which
        launch sends and `status` shows, never the job request again.  A
        ladder's alone; a benchmark's sweep has none.  A group is ONE JOB,
        and its members are the ones its rows record (:attr:`Job.members`,
        or one row alone), in the order prep formed it -- a member whose row
        a later prep dropped, its stage removed from the description, still
        among them: that job is what a launch of its number would send
        (`job-system.md` § 3, R-L7)."""
        from ..identity import stage_key
        out: List[Tuple[int, List[str]]] = []
        seen = set()
        for j in self.jobs:
            if j.group is None:
                continue
            members = list(j.members) if j.members else [j.name]
            key = (j.group, tuple(stage_key(m) for m in members))
            if key not in seen:
                seen.add(key)
                out.append((j.group, members))
        return out

    def members(self, number: int) -> List[str]:
        """The jobs prep formed group ``number`` of, in order -- ``[]`` for a
        number it formed none of."""
        return next((m for n, m in self.groups() if n == number), [])

    def group_of(self, stage: str) -> Optional[int]:
        """The group ``stage`` was prepared in, or ``None`` for a stage not
        prepared."""
        job = self.job(stage)
        return job.group if job is not None else None

    # ----- structural validation ------------------------------------- #

    def validate(self) -> List[str]:
        """Return human-readable structural errors (empty == OK).  Checks
        the invariants the engines can't recover from -- exactly the same
        discipline the description's own stage validation applies.

          * non-empty; ``kind`` known;
          * unique job names (the dir + ``-J`` collide otherwise);
          * every ``warm.requires_same`` names a trait this job HAS.

        No acyclic/ordered check: a job's ``continues_from`` names a stage
        before it in the ladder (`ladder.stage_before`), never a job it
        waits on, so there is no graph to be cyclic.
        """
        errors: List[str] = []
        if self.kind not in _KINDS:
            errors.append(f"kind = {self.kind!r}: must be one of {_KINDS}")
        if not self.jobs:
            errors.append("jobs: empty; a JobSet needs at least one job")
            return errors
        seen: set = set()
        for i, j in enumerate(self.jobs):
            prefix = f"jobs[{i}]({j.name})"
            if j.name in seen:
                errors.append(
                    f"{prefix}.name: duplicate; job dirs / -J names collide")
            for w in j.warm:
                # A condition on a trait this job does not declare can never be
                # satisfied, so the file would simply never arrive -- and the
                # WRONG kind of silence, because "fail safe" here means the
                # stage starts cold while everything reports success.  The
                # comparison is fail-safe on purpose (:func:`warm_carry`); the
                # DECLARATION being unsatisfiable is a producer bug, and the
                # producer is who this message is for.
                if w.requires_same and w.requires_same not in j.traits:
                    errors.append(
                        f"{prefix}.warm {w.name!r} requires the same "
                        f"{w.requires_same!r}, which this job does not "
                        f"declare in traits ({sorted(j.traits) or 'none'}): "
                        f"the condition could never be met, so the file would "
                        f"never be carried")
            seen.add(j.name)
        return errors


#: Every key `job-set.json` carries at its top -- its writer's own
#: (:meth:`JobSet.to_dict`), which the reader checks the file against.
JOBSET_KEYS = tuple(JobSet(name="", engine="", kind="").to_dict())


__all__ = ["FILENAME", "Resources", "WarmFile", "Job", "JobSet", "SCHEMA"]
