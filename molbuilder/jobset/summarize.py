"""The sweep's reader — trials' artifacts → ``bench-result.json``.

Everything it reads is the JOB SET's — `job-set.json` for discovery,
`materialize` for the trial directories, the winner's own deck for the
mechanism — and its verdict is a report a person reads, and writes into
`job-request.json` (nothing applies it: there is no second rung,
`job-system.md` § 7).

Serves ``molbuilder jobset summarize bench`` (step 6 u4): discovery keyed
by ``job-set.json``'s own data, each trial parsed with the pure parsers in
:mod:`molbuilder.bench.result`, the verdict written as a proposal of
WHAT WAS MEASURED -- the winning configuration and its knobs.  A wall
and a memory are NOT proposed (`execution/generator.md` § 4.3a).

Serves ``molbuilder jobset summarize task`` too: a kind's summary on its
engine (:class:`TaskSum`, the kind table's ``sum`` part), each option it
reads declared with its rule (:class:`SumOption`), every pair's summary
and option (:func:`summaries`, :func:`sum_options`) and the values a
calculation is asked for in words (:func:`asked_of`;
`execution/job-system.md` § 5.3, *The summary's options*).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from ..bench.result import (
    BenchPoint, BenchResult, build_bench_result, compare_asked_to_ran,
    machine_brief, machine_census, mismatch_phrase, parse_effective_run,
)
from ..parse.dirs.record import SETUP_HEAD, read_part



def deck_item(deck: Path, item: str, engine: str) -> Optional[str]:
    """What a trial's deck says for catalogue item ``item`` -- by the
    keyword the item writes, read as ``engine`` reads its deck
    (`script_emit.deck_values`, the engine's keyword reader) -- or ``None``
    where the deck states none; the first match, as that reader reads."""
    if not deck.is_file():
        return None
    from ..engine_table import read_deck
    from ..script_emit import deck_values
    said = deck_values(item, engine, read_deck(engine, deck))
    got = next(iter(said.values()), None)
    return None if got is None else str(got).split()[0]


def parse_point(label: str, run, device: str,
                knobs: Dict, point: Optional[Dict] = None, *,
                engine: str) -> BenchPoint:
    """Parse one point's artifacts -- the files of its ``run``, the run
    door's `Run` (``None``: no run of ours there yet) -- into a
    :class:`BenchPoint`; ``device`` is its lane, ``cpu`` or ``gpu``, and
    ``engine`` the calculation's, whose keyword reader reads its deck.
    Every file is the run's own, so a point's figures never mix two runs."""
    metrics: Dict = {}
    knobs = dict(knobs)
    # What the JOB SET asked for, snapshotted BEFORE the recovery below
    # can fold an observation into it.  A CPU point whose job-set carries
    # no rank count has it recovered FROM the .out -- comparing that
    # against the same .out is comparing a number with itself, and the
    # empty result reads as "checked and matched" when nothing was
    # checked.  The asked side must never contain a measurement.
    asked = dict(knobs)

    # THROUGH THE REGISTRY, like every other file this project reads.
    # The wrapper's three instruments -- the SCF-timing tee, the monitor
    # log and the utilisation samples -- are registered parsers
    # (`parse.md` § 5c).
    from molbuilder.parse.instruments import metrics_of as _metrics
    from molbuilder.parse.instruments import utilisation as _utilisation
    from ..runfiles import ROLE_MONITOR_LOG, ROLE_UTIL_CSV

    # SECONDS PER ITERATION from the trial's stamped SCF rows, by the one
    # rule every surface uses (`scf_timing_rows.timing_of`, `model/parse.md`
    # § 5c): the SIESTA family's tee, else a PySCF trial's progress log,
    # whose rows its deck stamps.  The tee's registered parser wraps the same
    # function.
    from molbuilder.parse.instruments.scf_timing_rows import (
        timing_file, timing_of, timing_roles)
    _timing = (timing_file({r: run.file(r) for r in timing_roles()})
               if run is not None else None)
    metrics.update(timing_of(_timing))

    _mon = _metrics(run.file(ROLE_MONITOR_LOG) if run is not None else None)
    bound = _mon.get("bound")
    machine: Dict = _mon.get("machine") or {}

    # Utilisation: the monitor's OWN means when it wrote them, the samples
    # otherwise -- ONE resolver decides, so the two sources cannot
    # disagree here (`parse/instruments/utilisation.py` owns the why;
    # user ruling 2026-09-03).
    util = run.file(ROLE_UTIL_CSV) if run is not None else None
    if util is not None:
        metrics.update(_utilisation(_mon, _metrics(util)))

    # The .out answers THE RANK COUNT -- the "Running on N nodes" launch
    # banner, in the first KB; how the trial ended is the run door's.
    out = run.stdout if run is not None else None
    out_head = read_part(out, head=SETUP_HEAD)
    # THE TRIAL'S STATE IS THE RUN DOOR'S (`runs.state_of`, the one
    # rule every surface says): `finished` only when the job exited 0 after
    # its output ended, never "completed" read off the output alone -- a
    # trial that failed after `>> End of run` would be ranked, and could win.
    state = "unknown"
    if run is not None:
        from ..runs import state_of
        state = state_of(run).state
    # THE KNOBS ARE WHAT WAS ASKED, and only that: the ranks the run got
    # are `effective`'s (below, SIESTA's own count).  Every trial states its
    # counts (`generator.md` § 4.3a).

    # What the trial REALLY ran with, and whether that is what it was
    # asked to run: a silent fallback (ELPA -> the CPU solver, a launcher
    # handing back fewer ranks, OMP_NUM_THREADS set in the environment)
    # must not yield a row whose label describes a run that never happened.
    _wlog = run.session_log if run is not None else None
    effective = parse_effective_run(out_head,
                                    read_part(_wlog))
    deck = run.deck if run is not None else None
    alg = (deck_item(deck, "diag_algorithm", engine) if deck is not None
           else None)
    if alg is not None:
        asked["diag_algorithm"] = alg
    # The block size the deck REQUESTED, recorded beside the one SIESTA
    # settled on.  Both travel in the record because the pair is useful
    # benchmark data -- but they are not compared, and a divergence
    # never bars a trial: see the note on ``compare_asked_to_ran``'s
    # pairs.  SIESTA adapting the block size to the rank count is
    # documented behaviour, not a trial running something else.
    bs = deck_item(deck, "block_size", engine) if deck is not None else None
    if bs is not None:
        try:
            effective["blocksize_asked"] = int(bs)
        except ValueError:
            pass                      # a non-numeric BlockSize: not ours to judge
    mismatch = compare_asked_to_ran(asked, effective)

    return BenchPoint(label=label, engine=device, knobs=knobs,
                      metrics=metrics, bound=bound, state=state,
                      effective=effective, mismatch=mismatch,
                      point=dict(point or {}), machine=machine)



def _read_environment(bundle: Path) -> Dict:
    """The machine a result was measured on, as data for ``bench-result.json``.

    Through the one door: it reads the object and asks it for its own
    dict, so the shape a result records is the shape the record has.  A
    copy that does not read or names no machine is refused by that door,
    naming it
    (`scheduler.record.UnknownTarget`): a result is never written as
    measured on no machine."""
    from ..scheduler.record import calculation_environment
    env = calculation_environment(bundle)
    return env.to_dict() if env is not None else {}


def _read_system(calc) -> Dict:
    """The system a sweep measured -- its engine and atom count -- from the
    DESCRIPTION, whose witness records exactly these two facts, as the
    verb opened it (A16)."""
    t = calc.task
    return {"engine": t.engine, "n_atoms": t.structure.atoms}


def _trial_run(calc, jobset, name: str):
    """THE TRIAL'S RUN, through the run door (`runs.run_of`): its latest
    run folder (`project-layout.md` § 1.5a) -- ``None`` while none is
    opened."""
    from ..runs import run_of
    from .materialize import latest_attempt
    from .naming import job_dir_names
    folder = latest_attempt(Path(calc.base) / job_dir_names(jobset)[name])
    return run_of(folder) if folder is not None else None


def discover_points_from_jobset(calc, jobset) -> List[BenchPoint]:
    """Discovery keyed by the DATA floor 3 wrote — the fold's reader
    (plan step 6 u4).

    Each trial's directory comes from the naming authority
    (``job_dir_names``) and its knobs from the job's own ``resources`` —
    never by parsing a directory name back (`job-contracts.md` § 6.3: the
    token is an identifier, not a parser target).

    **There is no stage parameter**: a described sweep's job-set lives in
    its stage's bench container, so the set IS the scope — every job in it
    belongs to the stage that was named at the surface.
    """
    from .model import gpu_request
    pts: List[BenchPoint] = []
    for j in jobset.jobs:
        # Knobs speak the EXCHANGE vocabulary -- the job-set's own field
        # names (jobset/model.Resources) -- because the choice they feed
        # goes straight back into an allocation (job-contracts § 6 note:
        # one language).
        # ALL THREE, every trial -- a CPU trial's `gres` is null, not
        # absent.  The GPU request goes
        # through the one door (`model.gpu_request`): its side and its
        # count are one answer.
        gpus = gpu_request(j.resources)
        knobs: Dict = {"mpi_np": j.resources.mpi_np,
                       "cpus_per_task": j.resources.cpus_per_task,
                       "gres": gpus.gres if gpus.uses else None}
        # A POINT WITH NO RUN YET has none (:func:`_trial_run`).
        pts.append(parse_point(
            j.name, _trial_run(calc, jobset, j.name),
            "gpu" if gpus.uses else "cpu", knobs,
            point=dict(j.point), engine=jobset.engine))
    return pts


def _winner_mechanism(calc, jobset, label: str) -> Dict:
    """HOW the winning trial computed -- read from ITS OWN deck, never
    re-derived (U13b).  The deck the trial RAN is
    on disk beside its results; its BENCH-MARKS block says gpu_mode and
    its body says the algorithm."""
    job = next((j for j in jobset.jobs if j.name == label), None)
    if job is None:
        return {}
    run = _trial_run(calc, jobset, label)
    deck = run.deck if run is not None else None
    text = read_part(deck)
    if not text:
        return {}
    mech: Dict = {}
    from ..deck_record import read_bench_marks_block
    marks = read_bench_marks_block(text) or {}
    if "gpu_mode" in marks:
        mech["use_gpu"] = str(marks["gpu_mode"]).lower() == "true"
    # Through the ONE deck reader, by the item.
    alg = deck_item(deck, "diag_algorithm", jobset.engine)
    if alg is not None:
        mech["diag_algorithm"] = alg
    return mech


def bench_record(calc, jobset, *, now_iso: Optional[str] = None
                 ) -> BenchResult:
    """The sweep's record, built ONE way — points, then the verdict, then
    HOW the winner computed.

    **Both readers of a sweep come through here** --
    ``run_summarize_jobset`` (which writes ``bench-result.json``) and
    ``sweep_view`` (which the Results tab reads) -- so one sweep has one
    verdict whichever door you came through (`bench-summary.md` B2).
    """
    res = build_bench_result(
        discover_points_from_jobset(calc, jobset),
        environment=_read_environment(Path(calc.base)),
        system=_read_system(calc),
        now_iso=now_iso)
    # HOW the winner computed, read from its own deck (U13b) -- part of the
    # verdict, not a decoration on the file that happens to be written.
    if res.choice.get("label"):
        mech = _winner_mechanism(calc, jobset, res.choice["label"])
        if mech:
            res.choice["mechanism"] = mech
    return res


def run_summarize_jobset(calc, jobset, *,
                         container, now_iso: Optional[str] = None,
                         stage: Optional[str] = None):
    """Summarize a described sweep: write ``bench-result.json`` (the
    archival record) into the benchmark's ``container`` and RETURN the
    report for the caller to print.

    Returns ``(BenchResult, out_path, report_text)``, where ``report_text``
    is ``None`` when there is no verdict to report.

    **The report is printed, not written** *(2026-09-04, user ruling)*.  The
    use it serves -- submit a sweep to a cluster, come back to the directory and read
    the answer -- is served by asking, which is what a terminal is for, and
    a report nothing consumes is a print.  `job-system.md` § 7.1.

    The record stays because it is the sweep's ARCHIVAL trace: the trials,
    their numbers, the machine each ran on, and the verdict, surviving the
    trials' artifacts being archived.  Nothing reads it back -- the panel
    recomputes through ``sweep_view`` -- and it is kept for that archival
    reason alone (settled 2026-09-06, user: *"keep it -- archiving a sweep
    IS a use"*, `job-system.md` § 7.1).
    """
    res = bench_record(calc, jobset, now_iso=now_iso)
    # ITS NAME BY ITS WRITER (`architecture.md` A16), in the benchmark's
    # container -- the catalogue's `bench` level -- through the one writer.
    from ..persist import write_json
    from ..runfiles import BENCH_RESULT_FILE
    out_path = Path(container) / BENCH_RESULT_FILE
    write_json(out_path, res.to_dict())
    return res, out_path, recommendation_text(
        res, kind=str(calc.task.calculation), stage=stage)



def recommendation_text(res: BenchResult, *, kind: str,
                        stage: Optional[str] = None
                        ) -> Optional[str]:
    """The benchmark's REPORT, printed by ``jobset summarize``, or ``None``
    when the result concludes nothing.

    **Nothing applies it.**  It is what the sweep found, said in
    sentences, for a person to read and act on -- and the action is writing
    an ``execution`` block in ``job-request.json``, which is the only thing
    ``prep task`` consults (`architecture.md` § 5.2).  *(User ruling:
    "the run parameter needs to be explicitly decided/written … benchmark
    recommendation should be named such that it is understood not as a user
    input but for result presentation.")*

    So this writes the exact JSON to paste, rather than a file to edit: the
    measurement stops one step short of the launch, and that step is a person
    deciding, visibly, in the file that records decisions.
    """
    if not res.choice.get("label"):
        return None
    from ..runfiles import JOB_REQUEST_FILE
    choice = res.choice
    knobs = choice["knobs"]
    mech = choice.get("mechanism") or {}
    stage_word = stage or "<stage>"

    # Nothing APPLIES this, and the line exists so a reader does not assume
    # the next run will use it.
    out = [f"molbuilder bench recommendation -- {stage_word}",
           "NOTHING APPLIES THIS.  It is what the benchmark found; the "
           "decision is yours to write.",
           ""]
    # The rationale already reads as a sentence ("G1N4C6 fastest (2.3
    # s/iter); vs ..."), so it is not labelled again.
    rationale = choice["rationale"]
    if rationale:
        out += [f"  {rationale}", ""]

    # WHAT TO WRITE -- the `execution` block that would use this winner:
    # each grid axis by its run-card name (`template.GRID_AXES`), read from
    # the record's field for it (`model.AS_RESOURCE`) -- naming them in the
    # RECORD's vocabulary would hand over a block `job-request.json`
    # refuses.  A device count is the trial's own `gres` request, its count
    # read by the door's own parser.
    from ..scheduler.quantities import parse_gres_flag
    from ..template import GRID_AXES
    from .model import AS_RESOURCE
    block: Dict = {}
    for name in GRID_AXES:
        field = AS_RESOURCE.get(name, name)
        said = knobs.get(field)
        if not said and said != 0:
            continue
        block[name] = (parse_gres_flag(str(said)) if field == "gres"
                       else int(said))
    # THE VALUE AXES TOO, from the winner's own POINT -- not only from
    # `mechanism`.  `mechanism` is HOW the winner computed (the eigensolver,
    # the device); a value axis like `block_size` is a coordinate of the
    # grid and lives in `point`.
    # `res.system["engine"]` -- the description's own answer, put there by
    # `_read_system` from `task.of`.
    # THE RUN CARD'S OWN SETTINGS, by the catalogue's one membership rule
    # (`template.items_in`) -- the machine's counts written above.
    from ..template import items_in
    vocab = {it.name for it in items_in("run_card", engine=res.system["engine"],
                                        kind=kind) if not it.allocation}
    for src in ((choice.get("point") or {}), (mech or {})):
        for name, val in sorted(src.items()):
            if name in vocab:
                block[name] = val

    if mech:
        out += ["  it computed with"]
        for name, val in sorted(mech.items()):
            out += [f"      {name} = {val!r}"]
        out += [""]

    if block:
        out += [f"To run at it, put this in {JOB_REQUEST_FILE} and save:", ""]
        import json as _json
        body = _json.dumps(block, indent=2, sort_keys=True).split("\n")
        out += ['    "execution": ' + body[0]]
        out += ["    " + ln for ln in body[1:]]
        out += [""]
    out += [f"Until you do, `prep task` launches at what {JOB_REQUEST_FILE} "
            "states, and",
            "refuses a launch value it states nowhere --",
            "a benchmark does not steer a run.",
            ""]
    return "\n".join(out)


def _fmt_duration(seconds: float) -> str:
    """``41`` -> ``41s``, ``245`` -> ``4m05s``, ``7523`` -> ``2h05m``.

    It formats a DURATION, not a wall clock (`model/parse.md` § 2a).
    """
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    m, sec = divmod(s, 60)
    if m < 60:
        return f"{m}m{sec:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def _point_table(points: List[BenchPoint]):
    """The measurement table: header line + one row per point, columns
    sized to their content.  What was ASKED (np/thr/gpu) sits beside what
    was MEASURED (s/iter, wall, peak memory, mean utilisation) so the
    scaling is readable across rows; ``algorithm`` is what the trial
    ACTUALLY ran (``effective``), so a silent eigensolver fallback shows
    in the table itself.  A value nothing measured prints ``--``.  EVERY
    COLUMN, EVERY SWEEP: a CPU trial's GPU columns say ``no gpu`` and
    ``--``, and a trial with no recorded machine ``--``.
    """

    def _num(v, fmt="{:g}"):
        return fmt.format(v) if isinstance(v, (int, float)) else "--"

    cols = [
        ("point", "l", lambda p: p.label or "--"),
        ("machine", "l", lambda p: machine_brief(p.machine) or "--"),
        ("np", "r", lambda p: _num(p.knobs.get("mpi_np"))),
        ("thr", "r", lambda p: _num(p.knobs.get("cpus_per_task"))),
        # A TRIAL THAT ASKED FOR NO GPU says so, as the page does
        # (`bench-summary.js`): `--` is a value nothing measured, and this
        # is an asked column.
        ("gpu", "l", lambda p: str(p.knobs["gres"] or "no gpu")),
        ("algorithm", "l",
         lambda p: str(p.effective.get("diag_algorithm") or "--")),
        ("s/iter", "r", lambda p: _num(p.s_per_iter())),
        ("iters", "r", lambda p: _num(p.metrics.get("iters_measured"))),
        # NAMED AFTER THE FIELD IT PRINTS: it is the MONITORED WINDOW, not
        # the job's wall time, and on a trial the scheduler killed it is a
        # lower bound.
        ("monitored", "r",
         lambda p: (_fmt_duration(p.metrics["monitored_elapsed_s"])
                    if isinstance(p.metrics.get("monitored_elapsed_s"), (int, float))
                    else "--")),
        # EACH MEMORY FIGURE IN THE CARD'S WORDS (`metrics_words`): the
        # terminal and the page say a trial's memory one way.
        ("peak-mem", "r",
         lambda p: metrics_words(p.metrics).get("mem_peak_gb", "--")),
        ("cpu%", "r",
         lambda p: _num(p.metrics.get("cpu_mean_pct"), "{:.0f}")),
        ("gpu-sm%", "r",
         lambda p: _num(p.metrics.get("gpu_sm_mean_pct"), "{:.0f}")),
        ("vram", "r",
         lambda p: metrics_words(p.metrics).get("gpu_vram_peak_gb", "--")),
        ("bound", "l", lambda p: p.bound or "--"),
        ("state", "l", lambda p: p.state),
    ]
    header = [name for name, _, _ in cols]
    body = [[fn(p) for _, _, fn in cols] for p in points]
    widths = [max(len(header[i]), *(len(r[i]) for r in body))
              if body else len(header[i]) for i in range(len(cols))]

    def _row(cells):
        return ("  " + "  ".join(
            cells[i].rjust(widths[i]) if cols[i][1] == "r"
            else cells[i].ljust(widths[i])
            for i in range(len(cols)))).rstrip()

    return _row(header), [_row(r) for r in body]


def summary_text(res: BenchResult, out_path: Path, *,
                 report: Optional[str] = None,
                 stage: Optional[str] = None, base=None,
                 sweep_next: Optional[str] = None) -> str:
    """The verb's stdout: the measurement table, the verdict, THE REPORT,
    and what to do next.  ``report`` is ``run_summarize_jobset``'s third
    return; ``stage`` names the stage the block is written for, ``base``
    the calculation the next step acts on (`commands`); ``sweep_next`` the
    sweep's own next step, given while a trial has not ended
    (`runstatus.sweep_next`), said last, winner or not.
    """
    lines = ["bench-summarize: measured points (fastest first)"]
    ranked = sorted(
        res.points,
        key=lambda p: (p.s_per_iter() if p.s_per_iter() is not None
                       else float("inf")))
    head, rows = _point_table(ranked)
    lines.append(head)
    for p, row in zip(ranked, rows):
        lines.append(row)
        # A trial that ran something else is not a slower trial, it is a
        # different experiment.  Say so on its own line rather than
        # leaving the reader to find it in the JSON.
        if p.mismatch:
            lines.append(f"    !! ran something other than asked: "
                         f"{mismatch_phrase(p.mismatch)} "
                         f"-- excluded from the choice")
    # WHICH MACHINES, said plainly when there is more than one kind
    # (`generator.md` § 4.4b).  A statement, not a warning: a mixed
    # CPU/GPU sweep spans machines by construction and may be exactly the
    # intended experiment -- the reader judges the comparison, this line
    # makes sure they know it is one.  ONE census (`machine_census`),
    # shared with `sweep_view`'s payload.
    census = machine_census(res.points)
    if len(census) > 1:
        parts = ", ".join(
            f"{brief} ({n} trial{'s' if n != 1 else ''})"
            for brief, n in census)
        lines.append(
            f"  trials ran on {len(census)} kinds of node: {parts}")

    # THE VERDICT AS THE RECORD SAYS IT -- the winner, or the one sentence
    # saying why there is none (`bench.result.choose_winner`).
    if res.choice.get("label"):
        lines.append(f"  winner: {res.choice['rationale']}")
    else:
        lines.append(f"  no winner: {res.choice['none']}.")
    # The coverage clause (honesty on a partial sweep): a verdict drawn
    # from three of eleven prepared points says so on its face.
    if res.choice.get("label"):
        timed = sum(1 for p_ in res.points
                    if p_.state == "finished" and p_.s_per_iter() is not None)
        if timed < len(res.points):
            lines.append(f"  coverage: {timed} of {len(res.points)} prepared "
                         f"points measured -- the verdict ranks what ran.")
    lines.append(f"  wrote: {out_path}  (the record)")
    # THE CONNECTION SURFACE (roadmap § 0.1 B5): the summary ends with what
    # to do, not only what was found.  What to do is WRITE THE DECISION --
    # the report says what, and nothing applies it for you (`job-system.md`
    # § 7).
    if res.choice.get("label"):
        from ..runfiles import JOB_REQUEST_FILE
        stage_word = stage or "<stage>"
        # THE REPORT ITSELF, here on stdout: you asked the question, so the
        # answer belongs in the answer.
        if report:
            lines.append("")
            lines.append(report.rstrip())
            lines.append("")
        lines.append("  next:")
        lines.append(f"    1. put the `execution` block above in "
                     f"{JOB_REQUEST_FILE}, as stages.{stage_word}.execution or "
                     f"calculation-wide")
        # THE NEXT STEP IS THE ONE ANSWER'S (`job-system.md`, *The next
        # step*): the stage is then changed since prepared, and its group's
        # own next step -- a prep, a restore, waiting on the group before --
        # is the ladder door's, which `status` says.
        from .commands import command
        lines.append("    2. the stage is then changed since prepared; its "
                     "group's next step says how it is prepared again:")
        lines.append("         " + command("status", base=base))
    # A TRIAL STILL TO END, winner or not: the sweep's own next step, as
    # `status` says it -- the launch that sends the trials never sent (a
    # shelf the queue refused among them), or let them finish
    # (`job-system.md` § 7).
    if sweep_next:
        lines.append("")
        lines.append(sweep_next)
    return "\n".join(lines)


def sweep_view(calc, jobset) -> Dict:
    """The whole sweep, composed for a READER: the record a summarize
    would write, beside where every trial is right now.

    Contract: ``docs/web/bench-summary.md``.  Its **B1** is why this
    function is a composer and not an analysis: every figure here is
    produced by a door that already owns it --

      * :func:`discover_points_from_jobset` -- which trials, their knobs
        and their sweep coordinates;
      * :func:`~molbuilder.bench.result.build_bench_result` -- the record,
        including ``choice``: the VERDICT, which is
        :func:`~molbuilder.bench.result.choose_winner`'s answer and
        already refuses to crown a trial that ran something other than
        what it was asked for;
      * :func:`~molbuilder.jobset.runstatus.jobset_status` -- queued /
        running / failed, which ``BenchPoint.state`` does NOT answer (that
        field describes the artifacts on disk, not the run's position).

    Nothing is recomputed here.  **B2** is the reason that matters: a
    figure worked out a second way can disagree with the one its door
    states, and a view comparing six trials has six chances to do that.

    Unlike :func:`run_summarize_jobset` this writes no record and no
    proposal -- the one thing it may write is a run's ending, once, when
    the status it reads finds the run ended -- so it is safe to call while
    the sweep is still running, which is exactly when a person watches it.

    Returns a JSON-ready dict.  ``trials`` is one entry per job, in the
    job-set's own order.
    """
    from .runstatus import jobset_status

    # ONE record-builder, shared with `run_summarize_jobset` -- so the
    # verdict this view shows is the verdict that gets written, down to
    # `choice["mechanism"]`.  Composing it here a second time is what B2
    # forbids.
    from ..runrecord import stamp
    res = bench_record(calc, jobset, now_iso=stamp())
    points = res.points
    status = jobset_status(calc, sweep=jobset)

    # THE JOIN IS THE JOB'S NAME: a BenchPoint's label and a StageStatus's
    # name (its StageRef's, `naming.stage_refs`) are both it.
    status_of = {s.name: s for s in status.stages}

    from ..bench.result import asked_and_ran
    from ..wrapper_log import NODE_KEYS
    trials = []
    for p in points:
        st = status_of[p.label]
        # WHAT THE RUN SETTLED that the card's other lines do not already
        # say: a knob it was asked is the knob line's, the node the machine
        # line's, a value that differs from what was asked the mismatch
        # line's -- one fact, one line (B2).
        said = {ran for asked, ran in asked_and_ran() if asked in p.knobs}
        said.update(NODE_KEYS)
        said.update(p.mismatch)
        trials.append({
            "label":      p.label,
            "engine":     p.engine,
            "point":      dict(p.point),
            "knobs":      dict(p.knobs),
            "effective":  {k: v for k, v in p.effective.items()
                           if k not in said},
            "mismatch":   dict(p.mismatch),
            "metrics":    dict(p.metrics),
            "metrics_words": metrics_words(p.metrics),
            "s_per_iter": p.s_per_iter(),
            "bound":      p.bound,
            # What kind of node was under the run, and its one short
            # spelling -- SPELLED HERE, because the page composes nothing
            # (B1): a second brief-rule in JS would be two spellings of
            # one node.  "" when the record has no [MACHINE] line.
            "machine":       dict(p.machine),
            "machine_brief": machine_brief(p.machine),
            "state":      st.state,     # where the RUN is (§ 2's door)
            "detail":     st.detail,
            "dir":        st.dir,
            "attempts":   list(st.attempts),
        })

    # WHICH MACHINES are in play -- THE census (`machine_census`, the
    # same one the terminal statement reads), as JSON.  The page states
    # it when there is more than one and never judges it (`generator.md`
    # § 4.4b, bench-summary.md B5).
    machines = [{"brief": brief, "trials": n}
                for brief, n in machine_census(points)]

    return {
        "name":         status.name,
        "engine":       status.engine,
        "kind":         getattr(jobset, "kind", ""),
        "n_running":    sum(1 for s in status.stages
                            if s.state == "running"),
        "n_queued":     sum(1 for s in status.stages
                            if s.state == "queued"),
        "generated_at": res.generated_at,
        "environment":  res.environment,
        "system":       res.system,
        # The verdict, whole -- the winner, or `none`: why there is none.
        "choice":       res.choice,
        "varied":       swept_coordinates(points),
        "machines":     machines,
        "trials":       trials,
        "n_trials":     len(trials),
        "n_done":       sum(1 for s in status.stages if s.state == "finished"),
    }


def metrics_words(metrics: Dict) -> Dict[str, str]:
    """EACH MEMORY FIGURE OF A TRIAL'S ``metrics`` IN WORDS -- the peak and
    the accelerator's peak, ``{key: words}`` -- as every page says a run's
    memory (`instruments.utilisation.memory_words`): what the bench card
    draws them in (`web/bench-summary.md`, *what it used*).  A figure not
    measured has none."""
    from ..parse.instruments.utilisation import memory_words
    return {k: memory_words(metrics[k])
            for k in ("mem_peak_gb", "gpu_vram_peak_gb")
            if isinstance(metrics.get(k), (int, float))}


def swept_coordinates(points: List[BenchPoint]) -> List[str]:
    """Which coordinate keys this sweep actually VARIED, ascending.

    Selection, not measurement: it reads each trial's ``point`` (the
    coordinate the sweep declared -- `generator.md` § 4.3a) and keeps the
    keys that do not hold the same value everywhere.  A view plots the
    verdict axis against one of these; a sweep that varied nothing
    comparable gets ``[]`` and is shown as a table rather than a chart of
    one column (bench-summary.md § 3).
    """
    keys = sorted({k for p in points for k in (p.point or {})})
    varied = []
    for k in keys:
        seen = {repr(p.point.get(k)) for p in points if p.point}
        if len(seen) > 1:
            varied.append(k)
    return varied


class SumError(Exception):
    """A summary that cannot be made from what has landed -- said in its
    reader's words."""


@dataclass(frozen=True)
class Summed:
    """What a summary wrote: the table it prints, its files in the order
    they are said, and what the ledger records beside its event."""
    text: str
    written: Tuple[Path, ...]
    ledger: Mapping[str, Any]


@dataclass(frozen=True)
class SumOption:
    """ONE OPTION A SUMMARY READS, judged per calculation
    (`execution/job-system.md` § 5.3, *The summary's options*; the
    declaration, `execution/architecture.md` § 3.3): its
    ``name`` -- the keyword ``run`` takes it by, its flag the name with dashes
    by the one rule (`commands.option_flag`), its value a number
    (`_cli._sum_options`) -- the ``help`` the verb shows beside it;
    ``why_not``, the sentence why a calculation has nothing it applies to,
    ``None`` where it applies; and ``asks``, where a file needs it, the words
    the next step asks for its value in, after its flag (`job-system.md` § 5.3:
    a value only the person knows is asked for in words, never a
    ``<placeholder>``)."""
    name: str
    help: str
    why_not: Callable[[Any], Optional[str]]
    asks: Optional[str] = None


@dataclass(frozen=True)
class TaskSum:
    """WHAT ``summarize task`` ADDS UP for a kind on an engine -- the part
    its record names (``sum``, `execution/architecture.md` § 3.3), declared
    in a module of its own on this floor.

    ``event`` is the ledger's word for it; ``run(calc, base, *, say,
    **options)`` reads what has landed in ``calc`` and writes its files in
    ``base``, the folder as typed, saying each reading as it goes through
    ``say``; ``options``, the options it reads, each with the rule that
    says why a calculation has nothing it applies to (:class:`SumOption`);
    ``why_none``, why a calculation of the pair has nothing to add up --
    asked of the calculation (its description and template) -- ``None``
    when it has something, which every calculation has unless the pair
    says."""
    event: str
    run: Callable[..., Summed]
    options: Tuple[SumOption, ...] = ()
    why_none: Callable[[Any], Optional[str]] = lambda calc: None

    def option(self, name: str) -> Optional[SumOption]:
        """The option it reads by ``name``, or ``None``."""
        return next((o for o in self.options if o.name == name), None)


def sum_of(task) -> Optional[TaskSum]:
    """THE SUMMARY THIS DESCRIPTION'S PAIR NAMES -- its kind's record on its
    engine (``sum``, `execution/architecture.md` § 3.3): a transport
    calculation's record and data file (`engines/transport-results.md`), a
    SIESTA vibration's force-constant stages compared and its Raman across its
    stages (`engines/vibration.md` § 5.9, `engines/vibration-raman.md` § 3)
    -- or ``None``, a
    pair whose stages each write their own result.  The one door, asked by
    the verb (`_cli.summarize_cmd`), which says why when the description
    has nothing to add up, and by :func:`task_summary`."""
    from ..kind_table import part_of
    return part_of(task.calculation, task.engine, "sum")


def summaries() -> Tuple[Tuple[str, str, TaskSum], ...]:
    """EVERY PAIR THAT NAMES A SUMMARY -- ``(kind, engine, summary)``, in
    the kind table's order: what the verb offers and says, never a list of
    its own."""
    from ..kind_table import kind, kinds, part_of
    return tuple((k, e, part_of(k, e, "sum")) for k in kinds()
                 for e in kind(k).engines if part_of(k, e, "sum") is not None)


def sum_options() -> Tuple[SumOption, ...]:
    """EVERY SUMMARY'S OPTIONS, each name once, in the table's order --
    what `summarize` offers as its options (`_cli.summarize_cmd`)."""
    seen: Dict[str, SumOption] = {}
    for _k, _e, got in summaries():
        for option in got.options:
            seen.setdefault(option.name, option)
    return tuple(seen.values())


def task_summary(calc) -> Optional[TaskSum]:
    """What `summarize task` adds up for the calculation ``calc`` -- its
    pair's summary (:func:`sum_of`), or ``None`` when there is none or it
    has nothing to add up (``why_none``): the task's next step
    (`runstatus.jobset_status`, `job-system.md`, *The task*)."""
    got = sum_of(calc.task)
    return got if got is not None and got.why_none(calc) is None else None


def asked_of(calc, summary: TaskSum) -> Tuple[SumOption, ...]:
    """THE OPTIONS ``calc``'S SUMMARY NEEDS A VALUE FOR -- each that a file
    needs (``asks``) and that applies to it: what the next step asks for in
    words (`runstatus._steps`)."""
    return tuple(o for o in summary.options
                 if o.asks is not None and o.why_not(calc) is None)


__all__ = [
    "parse_point", "discover_points_from_jobset", "run_summarize_jobset",
    "sweep_view", "swept_coordinates", "metrics_words",
    "bench_record",
    "summary_text",
    "recommendation_text", "sum_of", "summaries", "sum_options",
    "task_summary", "asked_of", "TaskSum", "SumOption", "Summed", "SumError",
]
