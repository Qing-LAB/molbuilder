"""A GROUP: the stages that run as one job, by the number each states in
the job request (`execution/job-request.md` § 3.3).

Stages that do not build on one another -- a transport ladder's seed and its
two leads -- wait in the queue once instead of once each.  Each member is
prepared as it would be alone and keeps its own run, deck, run script
and records; the group is written on each member's job (`Job.members`) with
one header for the group's job, and launch sends that job, walking the
members in the ladder's order.

This module answers the group's questions, each in one place:

* **does a stage build on another** (`ladder.upstream_of`) -- the one fact
  the description already states, the ladder's: the inputs a linked kind's
  rungs take, the stage a stage continues from (an independent stage's
  stage before, a displacement sweep's later stage's first) -- and so
  **the numbers a new calculation takes** (:func:`default_groups`,
  :func:`fresh_groups`) and **whether the stated ones keep it**
  (:func:`check_groups`);
* **can the members share one job's request** (:func:`envelope`) -- one queue,
  one count of ranks, cores per rank and GPUs; the wall the sum of theirs,
  the memory the largest;
* **what the group's files are called** (:func:`names_for`,
  `runfiles.GroupNames.of_stages`) -- one
  ``GroupNames`` from the members' tokens, in order.

The numbers are the job request's when prep forms the jobs, and the plan's
once it has: launch sends what prep formed, named by its rows
(:func:`names_in_plan`, :func:`sequence_in_plan`; `job-system.md` § 3).
What a stage builds on is the description's.  A function that asks both
takes both, and reads each as itself (A17).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Sequence, Set, Tuple

from ..runfiles import GROUP_HEADER, GroupNames
from .placement import LAUNCH_FIELDS

if TYPE_CHECKING:
    from .model import Resources


class GroupError(ValueError):
    """The stages named cannot be one group -- the message says which and
    why, in the person's words."""


#: WHAT ONE JOB'S MEMBERS SHARE (`job-request.md` § 3.3) -- each
#: `Resources` field, by its word.  A run card's key is read through the
#: exchange map (`model.AS_RESOURCE`: SIESTA's `omp_threads` and PySCF's
#: `threads` are `cpus_per_task`, `gpu_count` the count in `gres`); the GPU
#: binding is the calculation's (`allocation.gpu_binding`).  The wall is
#: the members' summed and the memory the largest, so neither is here.
SHARED = {k: (LAUNCH_FIELDS[k].words if k in LAUNCH_FIELDS else "GPU use")
          for k in ("domain", "mpi_np", "cpus_per_task", "gres", "use_gpu",
                    "gpu_binding")}



def card_shares(request, stage: str) -> dict:
    """``stage``'s run card on what a job's members share (:data:`SHARED`),
    by field, as the run takes it (`resolve.card_as_run`: each value as the
    setting door spells it, a setting no card states at the catalogue's one
    default), a queue none states at the allocation's (`job-request.md`
    § 3.2a) --
    ``None`` where nothing answers, and everywhere for a ladder with no
    request yet."""
    if request is None:
        return {f: None for f in SHARED}
    from ..resolve import card_as_run
    from .model import AS_RESOURCE
    taken = {"domain": request.allocation.domain or None,
             **card_as_run(request, stage)}
    card = {AS_RESOURCE.get(k, k): v for k, v in taken.items()}
    return {f: card.get(f) for f in SHARED}


def may_join(task, request, stage: str, members: Sequence[str],
             template_text: Optional[str] = None) -> bool:
    """Whether ``stage`` may share the job ``members`` make, the group
    above it, by default (`execution/job-request.md` § 3.3: the defaults
    repeat the number above wherever that is allowed): it builds on none of
    them (`ladder.upstream_of`), and its run card states what theirs do on
    what a job shares (:func:`card_shares`) -- else prep would refuse the
    group (`job-system.md` R-P13).  The one rule every writer of numbers
    asks (:func:`default_groups`)."""
    return bool(members) and why_not_join(task, request, stage, members,
                                          template_text) is None


def summed_walls(walls) -> Optional[str]:
    """The wall of members run one after another in one job: their walls
    summed, in SLURM's spelling -- ``None`` where one states none
    (`execution/job-request.md` § 3.3)."""
    from ..scheduler.quantities import parse_walltime, slurm_time
    walls = list(walls)
    return (slurm_time(sum(parse_walltime(str(w)) for w in walls))
            if all(walls) else None)


def largest_memory(mems) -> Optional[str]:
    """The memory members sharing one job ask: the largest -- ``0``, all of
    the node's (`quantities.MEM_HELP`), the largest there is -- ``None``
    where none states one (`execution/job-request.md` § 3.3)."""
    from ..scheduler.quantities import parse_memory
    mems = [str(m) for m in mems if m]
    return ("0" if "0" in mems
            else max(mems, key=parse_memory) if mems else None)


#: Why a stage may not share one job with a stage it builds on
#: (`execution/job-request.md` § 3.3) -- said by the Task setup row and the
#: groups check alike.
ONE_AFTER_ANOTHER = ("one job runs its members one after another with "
                     "nothing handed between them")


def _clean_way_out(task, on: str) -> str:
    """THE OTHER WAY OUT, where there is one, as a clause each sentence
    joins after its own: an independent stage builds on the stage before
    it only while it continues, so set clean it builds on nothing; a linked
    stage's input is its kind's, whatever its overrides say -- ``""``."""
    from .ladder import independent
    return (f"for it to start from its own deck rather than from {on}, set "
            f"its `restart` override to `clean`" if independent(task) else "")


def why_not_join(task, request, stage: str, members: Sequence[str],
                 template_text: Optional[str] = None) -> Optional[str]:
    """Why ``stage`` may not share the job ``members`` make -- the sentence
    the Task setup page shows beside its row (`web/task-setup.md` § 5),
    said here and nowhere else -- or ``None`` where :func:`may_join` says
    it may.  The three conditions, each in words -- a job of its own, a
    stage that builds on the group above, a run card sharing otherwise;
    :func:`may_join` is this answering none."""
    if not members:
        return None
    # A STAGE ITS KIND MAKES A JOB OF ITS OWN (the kind table's
    # ``own_job``, asked of its resolved config): a Refine Raman stage --
    # joining no group, and joined by none.
    from ..kind_table import part_of
    from .ladder import stage_config, upstream_of
    own = part_of(str(task.calculation), str(task.engine), "own_job")
    for name in ((stage, *members) if own is not None else ()):
        words = own(stage_config(task, name, template_text))
        if words and name == stage:
            return f"`{stage}` {words}: give it a new group"
        if words:
            return (f"`{name}`, in the group above, {words}: give `{stage}` "
                    f"a new group")
    fed = upstream_of(task, stage, template_text) & set(members)
    if fed:
        named_ = ", ".join(f"`{n}`" for n in members if n in fed)
        way = _clean_way_out(task, named_)
        return (f"`{stage}` builds on {named_}, in the group above: "
                f"{ONE_AFTER_ANOTHER}" + (f" -- or, {way}" if way else ""))
    if card_shares(request, stage) != card_shares(request, members[0]):
        return (f"`{stage}`'s run card states other values than the group "
                f"above's on what one job shares; set them alike, or give "
                f"it a new group")
    return None


def default_groups(task, request=None,
                   template_text: Optional[str] = None) -> Tuple[int, ...]:
    """The numbers a new calculation takes (`execution/job-request.md`
    § 3.3): the first stage group 1; each later one the number above it
    wherever it may join that group (:func:`may_join`), else one more -- a
    transport ladder 1 1 1 2 3, an optimization ladder 1 2 3, stages set
    `restart: clean` 1 1 1.  ``request`` is the run cards they are asked
    against; ``None`` for a ladder that states none."""
    out: List[int] = []
    members: List[str] = []
    for st in task.stages:
        if out and may_join(task, request, st.name, members, template_text):
            out.append(out[-1])
            members.append(st.name)
        else:
            out.append(out[-1] + 1 if out else 1)
            members = [st.name]
    return tuple(out)


@dataclass(frozen=True)
class _Fresh:
    """A ladder before it is a description -- what :func:`default_groups`
    reads of one: the kind, the engine and the stages."""
    calculation: str
    engine: str
    stages: tuple


def fresh_groups(stages, *, engine: str, calculation: str,
                 template_text: str) -> Tuple[int, ...]:
    """The groups of ``stages``, a fresh ladder (`ladder.fresh_stages`), by
    :func:`default_groups` -- the rule a new calculation is numbered with,
    asked before any description holds the ladder: the hand-over's proposal
    (`web/handover-procedure.md`), which Task setup shows as what will be
    written."""
    like = _Fresh(calculation=str(calculation), engine=str(engine),
                  stages=tuple(stages))
    return default_groups(like, None, template_text)


def check_groups(task, request, template_text: Optional[str] = None
                 ) -> Optional[str]:
    """Why the stated groups cannot run -- a stage sharing a group with one
    it builds on, both named -- or ``None`` (`execution/job-request.md`
    § 3.3): one job runs its members one after another with nothing handed
    between them.  The numbers are the request's; what a stage builds on,
    the description's."""
    from .ladder import upstream_of
    seen: dict = {}
    for st in task.stages:
        number = request.group_of(st.name)
        members = seen.setdefault(number, [])
        fed = upstream_of(task, st.name, template_text) & set(members)
        if fed:
            names = [f"`{n}`" for n in members if n in fed]
            on = (", ".join(names[:-1]) + " and " + names[-1]
                  if len(names) > 1 else names[0])
            return (f"`{st.name}` is in group {number} with {on}, which "
                    f"it builds on: {ONE_AFTER_ANOTHER}, so `{st.name}` "
                    f"would start before you have looked at what {on} "
                    f"produced.  Give `{st.name}` a new group -- one more "
                    f"than the group above"
                    + (f"; or, {way}" if (way := _clean_way_out(task, on))
                       else "") + ".")
        members.append(st.name)
    return None


def envelope(jobs: Sequence) -> "Resources":
    """The one job's request the members share, or :class:`GroupError` naming
    the member that cannot: one queue (its placement's domain), one count of
    ranks, cores per rank and GPUs, one GPU binding; the wall the sum of the
    members' walls (they run one after another), the memory the largest."""
    from .model import GPU_FIELDS, GpuRequestError, gpu_request
    first = jobs[0]

    def shape(j):
        # the queue the placement bound, else the one stated; and the GPUs
        # it asks for, by the one door (`model.gpu_request`) -- none, 0 --
        # in place of the fields the door reads together (`GPU_FIELDS`)
        r = j.resources
        got = {w: getattr(r, f) for f, w in SHARED.items()
               if f not in GPU_FIELDS}
        try:
            gpus = gpu_request(r)
        except GpuRequestError as exc:
            raise GroupError(f"`{j.name}`: {exc}") from None
        got.update({"queue": (j.placement or {}).get("domain") or r.domain,
                    SHARED["gres"]: gpus.count if gpus.uses else 0})
        return got

    want = shape(first)
    for j in jobs[1:]:
        got = shape(j)
        differ = [k for k in want if got[k] != want[k]]
        if differ:
            raise GroupError(
                f"`{j.name}` cannot share `{first.name}`'s job: its "
                + ", ".join(f"{k} {got[k]!r} against {want[k]!r}"
                            for k in differ)
                + ".  A group's members share one job's request; state "
                  "the same for each, or "
                  "give them groups of their own.")
    wall = summed_walls(j.resources.time for j in jobs)
    mem = largest_memory(j.resources.mem for j in jobs)
    r = first.resources
    import dataclasses
    return dataclasses.replace(
        r, time=wall, mem=mem,
        exclusive=any(j.resources.exclusive for j in jobs))


def own_request(jobs: Sequence, points: int = 0) -> "Resources":
    """The request a group's own job sends -- what its own header asks
    (`scheduler.md` § 5.1): its members' shared request
    (:func:`envelope`) for several; a run of points', every point's wall
    (``points`` of them); a stage's own, alone.  Its queue the placement's
    domain, where prep placed it."""
    import dataclasses
    if len(jobs) > 1:
        r = envelope(jobs)
    elif points:
        r = envelope([jobs[0]] * points)
    else:
        r = jobs[0].resources
    domain = (jobs[0].placement or {}).get("domain") or r.domain
    return dataclasses.replace(r, domain=domain)


def sequence_request(requests: Sequence[Tuple[int, "Resources"]]
                     ) -> "Resources":
    """THE ONE REQUEST OF A SEQUENCE OF GROUPS (`job-system.md` § 6.0, *A
    sequence of groups*) -- ``requests``, each group's number and its own
    request (:func:`own_request`), in order -- or :class:`GroupError` naming
    what they cannot share: one queue, every group's; the LARGEST ranks,
    cores per rank and memory any group asks for; the walls summed; the
    node whole when any asks it; the GPUs the groups that use them ask
    alike -- one count, one binding.  A group asking less runs with its own
    card inside it; one using no GPU runs on its cores."""
    import dataclasses
    from .model import GpuRequest, GpuRequestError, gpu_request
    queues = {n: r.domain for n, r in requests}
    if len(set(queues.values())) > 1:
        raise GroupError(
            "one job sits in one queue, and these groups name "
            + ", ".join(f"group {n} {q!r}" for n, q in queues.items())
            + " -- state one queue on their run cards, or send each alone")
    def asks(n, r):
        # THE DOOR'S ANSWER, its refusal the sequence's, naming the group
        try:
            return gpu_request(r)
        except GpuRequestError as exc:
            raise GroupError(f"group {n}: {exc}") from None
    gpu = [(n, r) for n, r in requests if asks(n, r).uses]
    # UNSTATED IS THE RULE'S, ON (`model.Resources.gpu_binding`): only an
    # explicit off differs.
    bindings = {n: r.gpu_binding is not False for n, r in gpu}
    if len(set(bindings.values())) > 1:
        raise GroupError(
            "one job binds its GPUs one way, and these groups ask "
            + ", ".join(f"group {n} {'on' if b else 'off'}"
                        for n, b in bindings.items())
            + " -- state the same `gpu_binding`, or send each alone")
    # ONE SET OF GPUS: a group that uses GPUs runs its ranks over every GPU
    # the job holds (the run script's rank helper spreads them over what the
    # scheduler gives), so the groups that use them ask the same count.
    counts = {n: asks(n, r).count for n, r in gpu}
    if len(set(counts.values())) > 1:
        raise GroupError(
            "one job holds one set of GPUs, which every group using GPUs "
            "runs on, and these groups ask "
            + ", ".join(f"group {n} {c}" for n, c in counts.items())
            + " -- state the same count, or send each alone")
    rs = [r for _n, r in requests]

    def largest(field: str):
        got = [getattr(r, field) for r in rs]
        return None if any(v is None for v in got) else max(got)
    gres = max((asks(n, r) for n, r in gpu),
               key=lambda g: g.count, default=GpuRequest()).gres
    return dataclasses.replace(
        rs[0], domain=rs[0].domain,
        mpi_np=largest("mpi_np"), cpus_per_task=largest("cpus_per_task"),
        gres=gres, use_gpu=bool(gpu),
        gpu_binding=(gpu[0][1].gpu_binding if gpu
                     else rs[0].gpu_binding),
        time=summed_walls(r.time for r in rs),
        mem=largest_memory(r.mem for r in rs),
        exclusive=any(r.exclusive for r in rs))


def sequence_names(base, task, request, numbers: Sequence[int]
                   ) -> GroupNames:
    """The names of a sequence of groups' one job -- its header, walk, log
    and launch record in `launch/`: the label and every member's token,
    the groups in order (`runfiles.GroupNames.of_sequence`)."""
    from .naming import stage_home
    return GroupNames.of_sequence(task.label, [
        stage_home(base, task, n).token
        for g in sorted(numbers) for n in request.members(g)])


def sequence_headers_holding(base, task, request,
                             numbers: Sequence[int]) -> List[Path]:
    """THE HEADERS A SEQUENCE OF GROUPS HOLDING ANY OF ``numbers`` IS SENT
    BY -- for each set of two groups or more of ``request`` with one of
    them among it, its header in `launch/` as :func:`sequence_names` names
    it, whether or not one is there: what a prep of the group takes away
    but the header it writes (`job-system.md` § 6.0, *A sequence of
    groups*).  Every set of the request's groups is named: a calculation
    holds a handful."""
    from itertools import combinations
    every = sorted(request.numbers)
    mine = set(numbers)
    return [sequence_names(base, task, request, seq).path(base, GROUP_HEADER)
            for k in range(2, len(every) + 1)
            for seq in combinations(every, k) if mine & set(seq)]


def named(groups, number: int) -> str:
    """Group ``number`` in words, by its members as well as its number --
    ``group 2 (device)`` -- since a group is matched by its members and a
    number shifts when a stage above it is removed
    (`execution/job-request.md` § 3.3): what a saved state's note and a way
    back name it by.  ``groups`` holds them -- the job request, a prep's;
    the plan, the jobs prep formed, a launch's (`JobSet.members`)."""
    return f"group {number} ({', '.join(groups.members(number))})"


def members_of(job) -> List[str]:
    """The members of the job ``job`` is prepared in, in order (`Job.members`,
    or itself alone)."""
    return list(job.members) if job.members else [job.name]


def same_members(a: Sequence[str], b: Sequence[str]) -> bool:
    """Whether two member lists are one job's -- the same stages in the same
    order, a name in any case one name (`engines/stages.md` § 2): how a
    prepared job is matched to the job request's group."""
    from ..identity import stage_key
    return [stage_key(m) for m in a] == [stage_key(m) for m in b]


def formed_again(request, jobs, numbers) -> List[int]:
    """The groups a prep of ``numbers`` names: those, and every group a
    member of a prepared job (``jobs``) of theirs is in now, wherever that
    job's members are no longer one group -- a job is formed again whole,
    in one prep (`job-request.md` § 3.3) -- until none is
    left out."""
    from ..identity import stage_key
    jobs_of = {stage_key(j.name): members_of(j) for j in jobs}
    out: Set[int] = set(numbers)
    while True:
        more = set()
        for n in out:
            members = request.members(n)
            for st in members:
                job = jobs_of.get(stage_key(st))
                if job is not None and not same_members(job, members):
                    more |= {request.group_of(m) for m in job
                             if request.group_of(m) is not None}
        if more <= out:
            return sorted(out)
        out |= more


def header_of(calc, job):
    """The header of the job ``job`` is prepared in -- a group of several's,
    in the calculation's `launch/`, named by its members' rows in ``calc``'s
    plan (:func:`names_in_plan`) -- or ``None`` for a job of one.  What a
    prep removes when that job is formed again, or when a member's row
    leaves the plan."""
    members = members_of(job)
    if len(members) < 2:
        return None
    return names_in_plan(calc.jobset, members).path(calc.base, GROUP_HEADER)


def names_in_plan(jobset, members: Sequence[str]) -> GroupNames:
    """THE NAMES OF THE ONE JOB PREP FORMED of ``members`` -- its header,
    walker and log in `launch/` -- by their rows in the plan: the plan's
    label and each member's token (`naming.run_names`), the names
    :func:`names_for` gave them when prep wrote it.  What launch sends
    (`job-system.md` § 3: never the description again)."""
    from .naming import run_names
    jobs = [jobset.job(m) for m in members]
    return GroupNames.of_stages(jobset.name, [run_names(jobset, j).stage
                                              for j in jobs if j is not None])


def sequence_in_plan(jobset, numbers: Sequence[int]) -> GroupNames:
    """The names of a sequence of the groups prep formed, ``numbers`` -- by
    their rows, as :func:`names_in_plan` names a group's: the names
    :func:`sequence_names` gave them when prep wrote its header."""
    from .naming import run_names
    return GroupNames.of_sequence(jobset.name, [
        run_names(jobset, jobset.job(m)).stage
        for g in sorted(numbers) for m in jobset.members(g)])


def names_for(base, task, members: Sequence[str]) -> GroupNames:
    """The names of the one job ``members`` make, as the description gives
    them -- its header, walker and log in `launch/`: the label and each
    member's token (`naming.stage_home`).  What prep writes; a job prep
    has written is named by its rows in the plan (:func:`names_in_plan`),
    and launch sends it so."""
    from .naming import stage_home
    return GroupNames.of_stages(task.label, [stage_home(base, task, n).token
                                             for n in members])


__all__ = ["GroupError", "SHARED", "card_shares", "summed_walls",
           "largest_memory",
           "may_join",
           "default_groups", "fresh_groups",
           "check_groups", "envelope", "named", "members_of",
           "same_members", "formed_again", "header_of",
           "names_for", "names_in_plan", "own_request", "sequence_names",
           "sequence_in_plan", "sequence_request",
           "sequence_headers_holding"]
