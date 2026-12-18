"""A job's placement -- what it asks a queue for, whether every value of it
is stated, and how it fits the queue it names (`execution/architecture.md`
§ 5.2, `job-system.md` § 6.0, `scheduler.md` R6).
Floor 3 (`execution/architecture.md` § 2.1).
"""
from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional

from ..scheduler.quantities import human_wall, mem_range
from .model import AS_RESOURCE


#: The run card's launch-shape items: the catalogue's machine items that size
#: the processes -- not `gpu_count`, which G5 refuses on its own and only for a
#: device run, and not `max_memory_mb`, a cap whose absence asks for nothing.
_SHAPE_ITEMS = ("mpi_np", "omp_threads", "threads")

class LaunchField(NamedTuple):
    """One launch value as a person meets it: ``words``, what they call
    it; ``flag``, the prep flag that states it (``None``: none does);
    ``shown``, an example beside the flag -- or, with no flag, where it is
    set."""
    words: str
    flag: Optional[str]
    shown: str


#: What a person calls each launch value, the flag that states it (``None``:
#: no flag does), and what is shown beside the flag -- or, with no flag, where
#: it is set: the words of the one refusal below, of the line that says where
#: each value came from, and of a flag's own refusal (`_cli`).
LAUNCH_FIELDS = {
    "domain":        LaunchField("queue", "--domain", "QUEUE"),
    "time":          LaunchField("time limit", "--time", "2-00:00:00"),
    "mem":           LaunchField("memory", "--mem", "64G"),
    "mpi_np":        LaunchField("ranks", "--np", "N"),
    "cpus_per_task": LaunchField("cores per rank", "--cpus-per-task", "N"),
    "gres":          LaunchField("GPUs", "--gpus", "N"),
    "max_memory_mb": LaunchField("memory cap", "--max-memory-mb", "MB"),
    "gpu_binding":   LaunchField("GPU binding", None,
                                 "allocation.gpu_binding"),
}


def flag_shown(field: str) -> str:
    """How a launch field is stated, as a refusal shows it: its flag and an
    example (``--np N``), or, with no flag, where it is set."""
    stated = LAUNCH_FIELDS[field]
    return f"{stated.flag} {stated.shown}" if stated.flag else stated.shown


def launch_refusal(allocation, *, engine: str, header: bool, shape: bool,
                   stage=None, queues=(), asked=None, base=None,
                   target=None):
    """**Why this launch cannot be written** -- ``None`` when every value it
    needs is stated (`execution/architecture.md` § 5.2; user, 2026-10-02:
    *"explicit job config is the only way allowed"*).

    ONE ANSWER, asked by `prep.plan_stage` with the whole assembly in hand,
    before anything is written -- for a run and for a benchmark alike; launch
    sends what prep wrote and asks nothing again (`scheduler.md` R9).  The
    renderers take what is stated and ask nothing again:

    * ``shape`` -- a RUN's processes: the engine's own launch-shape items
      (the catalogue's, so PySCF is asked its threads and never a rank
      count).  A benchmark's shape is its grid point, so it passes ``False``.
    * ``header`` -- a ``.sbatch`` is written for a queue (the target has a
      scheduler, and ``--no-sbatch`` was not given): the queue, the wall and
      the memory.

    Nothing here fills a value in -- not the target's width, not a rank per
    GPU, not a thread count of one, not a queue's ceiling, not the
    scheduler's default memory.  Each was a value nobody stated for that run,
    and a run is hours before anyone learns which one it got.  ``queues`` --
    the target's own, as its record holds them -- is the record's fact: a
    run naming none is shown them, their machines and the fit of ``asked``
    on each -- the work's request (:func:`queue_table`, `submission.md` S5),
    so one can be named; ``base``
    and ``target`` say
    which record that was, for the refusal that finds it lists none.
    """
    from ..runfiles import JOB_REQUEST_FILE
    from ..template import catalogue, select
    missing = []
    row_of = {}
    if shape:
        items = [item for item in select(catalogue(), engine=engine)
                 if item.name in _SHAPE_ITEMS]
        row_of = {item.name: item.label for item in items}
        for item in items:
            field = AS_RESOURCE.get(item.name, item.name)
            if getattr(allocation, field, None) in (None, ""):
                missing.append((field, item.name))
        # A RANK COUNT FOR AN ENGINE THAT RUNS ONE PROCESS (its record's
        # ``one_process``) names nothing it runs: its header asks one task,
        # and launch would have sent the count (`submit._sbatch_request`).
        from ..engine_table import engine as _engine
        if (getattr(allocation, "mpi_np", None) not in (None, "")
                and _engine(engine).one_process):
            return (f"{'stage ' + repr(stage) + ' ' if stage else ''}states "
                    f"a rank count ({LAUNCH_FIELDS['mpi_np'].flag}) for "
                    f"{engine}, which runs one process -- a rank count "
                    f"names nothing it runs; the cores it runs on are its "
                    f"threads (the run card's `threads`, or "
                    f"{LAUNCH_FIELDS['cpus_per_task'].flag}).")
    if header:
        for field in ("domain", "time", "mem"):
            if getattr(allocation, field, None) in (None, ""):
                missing.append((field, field))
        named = getattr(allocation, "domain", None)
        listed = [q.name for q in queues]
        who = f"{'stage ' + repr(stage) + ' ' if stage else ''}"
        if not listed:
            # A SCHEDULER WHOSE RECORD LISTS NO QUEUES has none a job could
            # name: probed off its scheduler, or not probed there -- renewed
            # by the record that answered's own steps (`scheduler.md` R6).
            return no_queues_said(base, target, who=who, named=named)
        if named and named not in listed:
            # A QUEUE THE RECORD DOES NOT LIST is not a queue this job can be
            # sent to.
            return (f"{who}names the queue {named!r}, which the target's "
                    f"record does not list -- it lists: "
                    f"{', '.join(listed)}.")
    if not missing:
        return None
    where = []
    for field, key in missing:
        words, stated = LAUNCH_FIELDS[field].words, flag_shown(field)
        # WHERE A PERSON STATES IT, on either road: the Task setup card that
        # writes it, the job-request.json key that card writes, and the flag --
        # the refusal reaches the page and the terminal alike.
        if field in ("domain", "time"):
            # A RUN's own lane is its run card; a BENCHMARK's, the What to
            # measure card (`job-request.md` § 3.2a, § 3.4a).
            card = (f'Task setup\'s "Where it runs" card ("allocation": '
                    f'{{"{key}": ...}} in {JOB_REQUEST_FILE})'
                    + (f' or this run\'s run card ("execution": '
                       f'{{"{key}": ...}})' if shape else
                       f' or its "What to measure" card ("bench_allocation": '
                       f'{{"{key}": ...}})'))
        elif field == "mem":
            card = ('Task setup\'s "Where it runs" card ("allocation": '
                    f'{{"mem": ...}} in {JOB_REQUEST_FILE})')
        else:
            card = (f'the run card\'s "{row_of[key]}" row on Task setup '
                    f'("execution": {{"{key}": N}} in {JOB_REQUEST_FILE})')
        line = f"  {words:<15} {card}, or {stated}"
        if field == "domain":
            line += "\n" + _the_queues(asked, queues, engine)
        where.append(line)
    what = ", ".join(f"{LAUNCH_FIELDS[f].words} ({k})" for f, k in missing)
    return (f"{'stage ' + repr(stage) + ' ' if stage else ''}states no "
            f"{what} -- and nothing fills one in"
            f".  State each:\n"
            + "\n".join(where))


def no_queues_said(base, target, *, who: str = "",
                   named: Optional[str] = None) -> str:
    """The refusal of work sent to a scheduler whose record lists no
    queues -- none a job could name -- with the record that answered and
    its renewal (`scheduler.md` R6): prep's, and the benchmark card's."""
    from ..scheduler.record import record_and_renewal
    which, renew = record_and_renewal(base, target)
    return (f"{who}{'names the queue ' + repr(named) + ', and ' if named else 'goes to a scheduler, and '}"
            f"the record it reads ({which}) lists no queues at all -- none a "
            f"job could name.  If that machine has queues, its record is out "
            f"of date: {renew}.")


def _the_queues(asked, rows, engine: str) -> str:
    """The target's queues, their machines, and the work's fit on each --
    what of its wall, memory, cores and GPUs it states (:func:`queue_table`)."""
    from ..engine_table import engine as _engine
    return queue_table(rows, request_of(
        asked, one_process=_engine(engine).one_process))


def request_of(resources, *, one_process: bool):
    """THE REQUEST a run makes of its queue (`scheduler.fit.Request`), as
    its header asks it (`runwrap._render_sbatch_for`): its processes -- a
    SIESTA run's ranks; ``one_process`` for an engine that runs one (PySCF)
    -- the cores each runs on, its GPUs (the one door,
    `model.gpu_request`), its memory and its wall.  An unstated value is
    ``None``, which never bars (`scheduler.md` R7); prep has refused an
    unstated one already (:func:`launch_refusal`)."""
    from ..scheduler import Request, parse_mem_gb
    from ..scheduler.quantities import parse_walltime
    from .model import gpu_request
    r = resources
    gpus = gpu_request(r)
    return Request(ranks=1 if one_process else r.mpi_np,
                   cpus_per_task=r.cpus_per_task,
                   gpus=gpus.count if gpus.uses else None,
                   mem_gb=parse_mem_gb(r.mem) if r.mem else None,
                   walltime_s=(parse_walltime(str(r.time)) if r.time
                               else None))


#: The values a run's placement records the source of -- its queue, wall
#: and memory, its ranks, cores per rank and GPUs (`job-system.md` § 6.0).
_PLACED = ("domain", "time", "mem", "mpi_np", "cpus_per_task", "gres",
           "max_memory_mb", "gpu_binding")

def placed(resources, environment, *, one_process: bool, what: str,
           sources=None):
    """``(placement, fit, refusal)`` -- the queue a job names, bound on the
    target's record with its whole request (:func:`request_of`) by the one
    binding (`scheduler.place`): what its job records of it -- the queue's
    name, partition and qos, and where each value came from (``sources``,
    `prep_inputs.fold_allocation`; a walk's, each field's every source
    among its members, as a tuple) -- and its FIT, the line prep says of it:
    the nodes that hold it and each limit it is over (`scheduler.md` R4,
    R6).  The fit is said, never recorded: it decides nothing.

    Never refused for the fit: the scheduler decides.  ``(None, "", why)``
    only when a statement is missing -- ``what`` names no queue the record
    lists (`job-system.md` § 5.0, checkpoint 4; § 6.0).  Launch sends what
    this placed and asks nothing again (`scheduler.md` R9)."""
    from ..scheduler.record import queues_of
    from ..scheduler.place import Unplaceable, place
    named = getattr(resources, "domain", None)
    try:
        bound = place(queues_of(environment),
                      request_of(resources, one_process=one_process),
                      named=named)
    except Unplaceable as exc:
        return None, "", f"{what}: {exc}"
    if bound is None:
        return None, "", None
    said = sources or {}
    return ({"domain": named, "partition": bound.partition, "qos": bound.qos,
             "from": {f: said[f] for f in _PLACED
                      if getattr(resources, f, None) not in (None, "")
                      and f in said}}, bound.fit.line, None)


def _sources_said(sources) -> str:
    """Where each launch value came from, by source, in the one vocabulary
    (`template.SAID`) -- ``wall, memory from the job request's allocation;
    ranks, cores per rank from the run card``."""
    from ..template import SAID
    by_source: dict = {}
    sources = sources or {}
    for field in LAUNCH_FIELDS:            # in the one order of the words
        if field in sources:
            by_source.setdefault(sources[field], []).append(
                LAUNCH_FIELDS[field].words)
    return "; ".join(f"{', '.join(fields)} from {SAID[source]}"
                     for source, fields in by_source.items())


def placement_line(placement) -> str:
    """A run's placement, as both doors say it -- the queue it was placed
    on and where each value came from (`job-system.md` § 6.0): ``placed on
    short (cpu/public) -- queue from the run card; wall, memory from the
    job request's allocation; ranks, cores per rank from the run card``."""
    if not placement:
        return ""
    said = _sources_said(placement.get("from"))
    return (f"placed on {placement.get('domain')} "
            f"({placement.get('partition')}/{placement.get('qos') or '-'})"
            + (f" -- {said}" if said else ""))


def stated_line(sources) -> str:
    """A run prepared with no header -- a machine with no scheduler, or
    ``--no-sbatch`` -- said as a placement is: where each value it states
    came from (`prep_inputs.fold_allocation`)."""
    said = _sources_said(sources)
    return f"no header -- {said}" if said else ""


def queue_table(rows, request) -> str:
    """**Every queue the target's record lists, its machines, and this job's
    fit on each** (`scheduler.md` R4, R6).

    The framework does not choose (user, 2026-08-23: *"just don't guess
    shit"*).  It shows what exists and how the job sits on each, and the
    person names one -- prep shows this when a run names none
    (:func:`launch_refusal`).  Which queue to spend a day of wall-clock
    in is a judgement about priority, contention and what else is running --
    none of which is on the target's record, and all of which the person
    has.

    **Each queue is up to three kinds of line**::

        1  htc   htc/public   4h   48-128   501-1511.2 GB   a100 x4, h100 x8, …
             - 128 cores  x137 node(s)  503.2-1511.2 GB  a30, h200   <- the
             - 48 cores  x69 node(s)  501-503.5 GB  a100, l40          machines,
           64 cores · 900 GB fits 3 of 212 nodes of htc (1%): …     when several
                                                                     <- the fit

    The cores and memory columns are the **ranges** across the queue's
    machines (`Domain.core_range`, `Domain.mem_range`), one number when
    every machine is the same.
    """
    from ..scheduler.fit import domain_ceiling_s, fit
    head = (f"  {'':2} {'name':<12} {'partition/qos':<22} {'max time':>9} "
            f"{'cores':>8} {'memory':>14}  gpu")
    lines = ["the target's record lists:", head]
    for i, d in enumerate(rows, 1):
        wall = human_wall(domain_ceiling_s(d))
        dev = ", ".join(x.type + (f" x{x.per_node}" if x.per_node else "")
                        for x in d.devices) or "-"
        lines.append(
            f"  {i:<2} {d.name:<12} {d.partition + '/' + (d.qos or '-'):<22} "
            f"{wall:>9} {d.core_range:>8} {d.mem_range:>14}  {dev}")
        for shape in _machine_lines(d):
            lines.append(f"       {shape}")
        lines.append(f"     {fit(d, request).line}")
    return "\n".join(lines)


def _machine_lines(row) -> List[str]:
    """The machines a domain holds, **one line per SIZE**.

    **A partition is a queue, not a machine type.**  Sol's ``htc`` is 48-,
    64-, 96- and 128-core nodes under one name.  The ``cores`` column above
    summarises them as a range; these lines are the machines themselves.

    **Grouped by size, and that is not cosmetic.**  `sinfo` reports one row
    per *gres group*, and on Sol `htc` has FOURTEEN -- nine of them 48-core
    rows differing only in which card they carry.  Sizes are what a person
    picking a machine is choosing between; the cards available AT each size
    ride along, because that is the pairing no single figure could state:
    on ``htc`` you can have 128 cores or you can have an A100, never both.

    Nothing is printed for a domain that holds ONE size: the ``cores``
    column already said it.
    """
    shapes = getattr(row, "node_types", None) or []
    by_size: Dict[int, Dict[str, Any]] = {}
    for t in shapes:
        c = t.get("cores")
        if not c:
            continue
        g = by_size.setdefault(int(c), {"nodes": 0, "dev": set(), "mem": []})
        g["nodes"] += int(t.get("nodes") or 0)
        g["dev"].update((t.get("gpu") or {}).keys())
        if t.get("mem_gb"):
            g["mem"].append(float(t["mem_gb"]))
    if len(by_size) < 2:
        return []
    out = []
    for c in sorted(by_size, reverse=True):
        g = by_size[c]
        bits = [f"{c:>4} cores", f"x{g['nodes']} node(s)"]
        if g["mem"]:
            bits.append(mem_range(g["mem"]))
        if g["dev"]:
            bits.append(", ".join(sorted(g["dev"])))
        out.append("- " + "  ".join(bits))
    return out


__all__ = ["placed", "launch_refusal", "no_queues_said", "LaunchField",
           "LAUNCH_FIELDS", "flag_shown",
           "placement_line", "queue_table", "request_of", "stated_line"]
