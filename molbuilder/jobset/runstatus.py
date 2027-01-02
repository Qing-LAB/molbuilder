"""Run-status reader — the "inform" layer
(`execution/job-system.md` § 2, rule 5: molbuilder informs; the user decides).

The resume contract is: **the modeling software resumes; molbuilder informs
and the user decides** (never auto-recovers — redoing a long run unknowingly
is a heavy penalty).  This module is the *inform* half: for a calculation --
its description's every stage, prepared or not -- it answers, per stage, *did
it finish? is it running? did it fail? are the warm-restart files there?* and
*what is each group's next step*, with the command each state calls for
-- so the manual continue is a one-glance decision.

REUSE, not reinvention: per-stage run state comes from
``parse.dirs.job.run_status`` (the directory-level status verb behind the Results
tab + JobMonitor; its schema is pinned by ``execution/running-a-job.md``
§ 4, the composer pattern by ``model/parse.md`` § 5); this module only adds the cross-stage
view (warm-file inventory + each group's next step).  It inspects the tree and changes
nothing but a run's end, written once through the run door (`runs.concluded`).

THE VIEWS A READER IS SHOWN (floor 6, `execution/architecture.md` § 2.1,
§ 3.2) are composed here over the run door (floor 2) and a run of points'
rows (floor 4), each run's points read once per answer: the views a folder
is read with (:func:`views_of` -- a calculation's ladder, :func:`ladder_view`;
a run of points, :func:`points_view`; the point a folder is), the one
reading of the run of points a file belongs to -- at its root or in a
folder below it (:func:`run_reading`),
how the run a file belongs to is doing (:func:`run_answer`), and the steps
of the point a file is the output of, read across the runs its steps are
read across (:func:`point_steps`).
"""

from __future__ import annotations

import dataclasses
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..calcdirs import where
from ..identity import BENCH, TASK, StageRef, jobs_as_typed
from ..parse.dirs.job import (FINAL_STATES, LIVE_STATES, NOT_ENDED_STATES,
                              completeness_of, its_run_words, status_words)
from ..paths import attempt_index, attempts_in
from .materialize import latest_attempt, launched_run
from .naming import job_dir_names, run_names, stage_refs
from ..runrecord import (CONTINUED_FROM, COPIED_IN_FROM, LaunchRecordError,
                         copied_in_said, launch_record, no_run_said)
from .commands import (block, command, launch_lines, launch_pending,
                       prep_group_lines, prep_of)
from .continuation import (PointsReading, gathered_lines, pending_words,
                           points_shown, read_run, relaunch_said,
                           stage_result, stage_shown, unreadable,
                           with_starts)
from .plan import resources_text, table_lines
from .ready import ITS_PREP_CLEARS, ready_words

# Engine-native warm-restart files keyed by the project id (system label),
# DERIVED from the one rules file (job-contracts § 4.2a; U3/W2).  The carry rows are status's
# question -- could a stage here hand state to the next one? -- asked of the
# one door with the calculation's folder, so its own list answers.
from ..warmfiles import warm_list as _warm_list
from ..paths import attempt_dir, attempt_name



# run_status states we treat as "this stage is done".
_DONE = "finished"


@dataclass(frozen=True)
class StageStatus:
    """One stage's status (read-only snapshot).

    **WHICH stage this is arrives as a whole :class:`~molbuilder.identity.
    StageRef`, not as a loose name and a loose number.** Carrying the ref means the resolver in ``naming`` is the only
    place one is ever made.
    """
    ref:        StageRef
    #: The stage's directory, or ``None`` before anything prepared it.
    dir:        Optional[str]
    #: ``described`` (not prepared: the ready door's word), or the run's state
    #: (`running-a-job.md` § 4.2, `job.RUN_STATES`).  ``queued`` is
    #: launched, its start not yet begun (no session log); a run whose start
    #: began with no output yet is ``running``.
    state:      str
    detail:     str
    warm_files: List[str] = field(default_factory=list)  # restart files present
    #: Which run this status was read from (``run-0``; a run of points', its
    #: points inside it), or ``None`` when no run is opened.
    attempt: Optional[str] = None
    #: Every run present (``run-<n>``), ascending -- the stage's history.  A
    #: launch again opens a new run folder and leaves the old one exactly as
    #: it was (§ 1.5), so this is the list of runs, not a counter that can
    #: be off.
    attempts: List[int] = field(default_factory=list)
    #: The run's launch record, whole, or ``None`` if it has not been
    #: launched.  Carried rather than picked apart so the per-stage view has
    #: the record without a SECOND reader of the same file -- the schema is
    #: versioned (``molbuilder/run-launch@1``) and may grow fields.
    launch: Optional[Dict[str, Any]] = None
    #: A QUEUED stage's standing as its scheduler states it here, or where
    #: to ask (`runs.standing_of`; `web/results.md` § 2.4); ``None`` for
    #: any other state.
    standing: Optional[Dict[str, Any]] = None
    #: A rung's one line about the scratch folder its run keeps -- the pair's
    #: ``scratch_status`` part's: a transport device's, what its run's
    #: ``tsgf/`` holds, or the size each lead's will have
    #: (`engines/transport.md` § 2a.11); ``None`` for every other rung.
    scratch: Optional[str] = None
    #: Its group's number in the description (`engines/stages.md` § 2), or
    #: ``None`` for a job set with no description beside it.
    group: Optional[int] = None
    #: Whether anything has prepared it -- a description's stage before its
    #: first prep is listed all the same (`job-system.md` § 5.3).
    prepared: bool = True
    #: Whether the run converged, as its output ended -- ``SCF yes`` /
    #: ``SCF NO``, ``geometry yes`` / ``geometry NO`` for a relaxation --
    #: or ``None`` before an output says (`job-system.md`, *What molbuilder
    #: does for you*, 4).  Beside the state, never folded into it: a run can
    #: finish and not converge (`parse.dirs.run_status`).
    converged: Optional[str] = None
    #: A run of points' points, in the listing order -- each the job's row
    #: shape (`runpoints.rows_of`: ``rel``, ``words``, ``phase``,
    #: ``round``, ``needs``, ``ended``, ``ran``, ``not_run``) with the
    #: point's wire form (its kind's ``to_wire()``), ``point`` (its words),
    #: ``folder``, ``state`` (its run's), ``opened`` (its folder is there),
    #: ``converged`` (its run's verdict), ``done``, ``why``,
    #: ``started_from``, ``continued_from``, ``taken_from`` and ``came_from``
    #: (the one composer's sentence; ``start_unread``, the reader's words,
    #: when its record does not read) and ``took``, as the run is shown
    #: (`continuation.points_shown`, `execution/runs-of-points.md` § 4.7) --
    #: or ``[]``.
    points: List[Dict[str, Any]] = field(default_factory=list)
    #: WHAT A STAGE NOT LAUNCHED YET, OR LAUNCHED AND NOT PLANNED YET, WILL
    #: RUN, where its kind knows it now --
    #: a Refine Raman stage's optical calls, each with its turn and its
    #: kind's words (`points.PointsOf.to_come`; `engines/vibration-raman.md`
    #: § 3): rows as the kind table's record's ``queue`` part reads them,
    #: never a run's points, so kept apart from :attr:`points`; ``[]``.
    to_come: List[Dict[str, Any]] = field(default_factory=list)
    #: What the run GATHERED from the rungs upstream -- ``<file> from <run>``
    #: each, the run's own ``.gathered-from`` (`runrecord.read_gathered_from`;
    #: `engines/transport.md` § 2a.11) -- or ``[]`` for a stage that gathers
    #: nothing.  A sweep's point adds what it alone took in its own row.
    gathered: List[str] = field(default_factory=list)
    #: The ready door's answer whole (`ready.readiness`), for a stage not
    #: launched: what its first launch takes, one line each, or what it
    #: waits for -- the refusal its prep, or its launch, would print, with
    #: its commands.
    takes: List[str] = field(default_factory=list)
    why: Optional[str] = None
    #: THE RUN IT IS A COPY OF -- the newest run's ``.copied-from``, a run of
    #: the finished calculation a transport calculation reuses, tree-relative
    #: (`runrecord.read_copied_from`; `engines/transport-reuse.md`); ``None``
    #: for a run made here, and for one whose record of it does not read
    #: (:attr:`start_unread`).
    copied_from: Optional[str] = None
    #: THE READER'S WORDS when the newest run's ``.copied-from`` does not
    #: read -- said beside its state, *copied in from* left blank, as a
    #: point's are (`continuation.point_rows`); ``None`` when it reads.
    start_unread: Optional[str] = None
    #: What the stage IS, the plan's columns: its deck, the restart files it declares
    #: -- what it would take from a run it continues from -- and the
    #: resources it asks for.
    script: Optional[str] = None
    carries: List[str] = field(default_factory=list)
    resources: Optional[str] = None
    #: CHANGED SINCE PREPARED -- each value its records give now otherwise
    #: than its prep recorded, ``name: was → now`` (`ready.Readiness.
    #: changed`; `job-system.md`, *The task*) -- and why its records
    #: cannot be compared now (``uncompared``).
    changed: list = field(default_factory=list)      # `prepared_with.Difference`
    uncompared: Optional[str] = None
    #: The job request's other grouping of the job prep formed it in, a
    #: note (`ready.Readiness.regrouped`): it launches as prepared.
    regrouped: Optional[str] = None
    #: ITS NEWEST RUN'S ANSWER, read once (`continuation.stage_shown`):
    #: what its state comes from, what :func:`every_run` takes for that run,
    #: and what the view that shows the stage's line and what it opens
    #: composes them from (:func:`ladder_view`) -- never on the wire, and
    #: no line composed here: a status shows none (`web/results.md` § 2.4).
    got: Any = field(default=None, repr=False, compare=False)

    @property
    def name(self) -> str:
        """The stage's name -- from the ref, so there is exactly one holder."""
        return self.ref.name

    @property
    def seq(self) -> Optional[int]:
        """Its assigned ordinal, read back off its deck -- NOT its row.

        ``None`` for a sweep point, which has no order at all
        (`project-layout.md` § 4.1).
        """
        return self.ref.seq

    def to_dict(self) -> Dict[str, Any]:
        """The wire form -- ``name`` and ``seq`` FLAT, not a nested ref.

        A surface reading JSON wants two plain fields; ``StageRef`` is how the
        library keeps them together, not a shape to export. Flattening here
        rather than nesting keeps this dict exactly what it has always been.
        """
        d = dataclasses.asdict(dataclasses.replace(self, got=None))
        d.pop("ref")
        d.pop("got")
        # A STAGE WHOSE RUN WAS COPIED IN, said by the one composer
        # (`runrecord.copied_in_said`), beside what it is a copy of.
        d["copied_said"] = (copied_in_said(self.copied_from)
                            if self.copied_from else None)
        return {"name": self.ref.name, "seq": self.ref.seq, **d}


@dataclass(frozen=True)
class GroupStep:
    """One group's place in the task's next step (`job-system.md`, *The
    task*, *The next step*): its number and stages, its state, a few words
    for where it stands, and the lines that move it -- none when it waits --
    and whether it is the next step; and the modes a page may launch it in
    (``modes``, :func:`_modes`) and, on a *failed* row whose line launches
    its stage again, that stage (``stage``) -- the launch a page names."""
    group: int
    stages: List[str]
    state: str
    words: str
    lines: List[str] = field(default_factory=list)
    next: bool = False
    modes: List[str] = field(default_factory=list)
    stage: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Its wire form, in the ladder answer (`web/results.md` § 2.4)."""
        return {"group": self.group, "stages": list(self.stages),
                "state": self.state, "words": self.words,
                "lines": list(self.lines), "next": self.next,
                "modes": list(self.modes), "stage": self.stage}


@dataclass(frozen=True)
class JobSetStatus:
    """The whole job-set's status + the resume pointer."""
    name:            str
    engine:          str
    stages:          List[StageStatus]
    first_incomplete: Optional[str]   # name of the first non-finished stage (resume here)
    complete:        bool             # every described stage finished
    #: The groups `prep task` offers (`ready.prep_offer`): every one that
    #: needs a prep and is preparable -- the next step when the first
    #: incomplete
    #: stage is not prepared.
    offer: List[int] = field(default_factory=list)
    #: The calculation's folder, so the commands the renderers print name it
    #: (`commands.command`).  Not part of the wire form.
    base: Optional[str] = None
    #: The stage a benchmark's sweep measures (`materialize.bench_stage_of`):
    #: its rows are trials, and its next step is its own verbs.  ``None``
    #: for a ladder.  Not part of the wire form.
    bench_of: Optional[str] = None
    #: THE NEXT STEP, every group's (:func:`_steps`) -- ``[]`` for a job set
    #: with no description beside it.
    steps: List[GroupStep] = field(default_factory=list)

    @property
    def stands(self) -> str:
        """WHERE THE TASK STANDS, in a line -- *every group finished*, by
        the next step's own rule (:func:`_every_group_finished`), or each
        group and its words (:attr:`steps`): the transport tab's meta line
        for a calculation it extends (`engines/transport-reuse.md` § 11, *On
        the page*).  Not :attr:`complete`, every stage's newest run: a group
        held by a job is not finished."""
        if _every_group_finished(self.steps):
            return "every group finished"
        return "; ".join(f"group {g.group} {g.words.rstrip('.')}"
                         for g in self.steps)

    def to_dict(self) -> Dict[str, Any]:
        """THE WIRE FORM -- the Results tab's ladder is this (`web/results.md`
        § 2.4), the next prep's answer included."""
        return {
            "name": self.name, "engine": self.engine,
            "first_incomplete": self.first_incomplete,
            "complete": self.complete,
            "stages": [s.to_dict() for s in self.stages],
            "offer": self.offer,
            "steps": [g.to_dict() for g in self.steps],
        }


def _warm_present(run_dir: Path, label: str, engine: str,
                  calculation: Optional[str], base) -> List[str]:
    """Which engine warm-restart files exist in the run folder ``run_dir``
    -- by the list in effect for the calculation in ``base``, its kind's
    (``calculation``; every kind's where no description says it), whether
    or not the stage itself continues: what a next stage could take
    (`job-contracts.md` § 4.2a), its own suffixes the vocabulary the
    composer is handed (a calculation's own copy may name a file no table
    of the catalogue declares)."""
    out: List[str] = []
    from ..runfiles import compose
    carried = _warm_list(engine, calculation, base).carry
    for ext in carried:
        f = run_dir / compose(label, ext, roles=carried)
        if f.is_file():
            out.append(f.name)
    return out


def run_folders(calc, stage: str):
    """EVERY RUN OF A STAGE of ``calc``, the calculation whole, as folders
    -- ``(folder, point)``: each attempt ``run-<n>`` in order and, for a rung
    of points, each of its points' folders there (`PointsOf.points_in`),
    ``point`` ``None`` for a run with no point level -- the declaration's walk
    alone, no state asked: the memory a stage needs (`jobset.memory`) asks it;
    a reader of the runs' states reads each run once (:func:`every_run`)."""
    from .points import points_of
    declared = points_of(calc.task)
    stage_dir = calc.home(stage).dir
    for n in attempts_in(stage_dir):
        run_dir = attempt_dir(stage_dir, n)
        folders = ([(p, pt) for p, pt in declared.points_in(
            calc, stage, run_dir) if p.is_dir()]
                   if declared is not None else [])
        yield from folders or [(run_dir, None)]


def runs_of(calc) -> "List[tuple[str, Path]]":
    """EVERY RUN OF ``calc``, as ``(stage, folder)``, stage by stage in its
    ladder's order and each stage's as :func:`run_folders` walks them -- not the
    order they ran in, a stage being launched again on its own: what a run
    continued from is its own record (`runrecord.read_continued_from`)."""
    return [(stage.name, folder) for stage in calc.task.stages
            for folder, _point in run_folders(calc, stage.name)]


def _at_work(reading: PointsReading, run: Path):
    """THE POINT AT WORK of a run of points read once (``reading``) --
    the point running; else the last, in the listing order, whose run holds
    an engine output (its row's ``output``); ``None`` before any has
    (`architecture.md` § 3.2) -- as ``(row, folder)``."""
    from ..calcdirs import RunPlace
    rows = reading.rows
    pick = (next((r for r in rows if r["state"] == "running"), None)
            or next((r for r in reversed(rows) if r.get("output")), None))
    return ((pick, RunPlace.of(run).point(pick["rel"]))
            if pick is not None else (None, None))


def _run_opens(run: Path, at_opens: Optional[str]) -> Optional[str]:
    """WHAT A RUN OF POINTS OPENS (`web/results.md` § 3a): its own result
    where its root holds one -- a transmission run's, its calculation's
    report (`runs.openable`) -- else ``at_opens``, the file its point at
    work's folder opens; ``None`` with neither."""
    from ..runs import openable
    own, _trail = openable(run)
    return own if own is not None else at_opens


def _report_at(calc, opens: Optional[str], point) -> Dict[str, Any]:
    """WHETHER WHAT A ROW OR A VIEW OPENS IS ITS CALCULATION'S REPORT
    (``opens_report``), and the point it opens it at (``opens_at``, in its
    one wire form; `web/results.md` § 0.3, § 2.4) -- the one rule for a run's
    row, a stage's row and a stage's folder."""
    from ..calcdirs import description_path
    report = (opens is not None
              and Path(opens) == description_path(Path(calc.base)))
    return {"opens_report": report, "opens_at": point if report else None}


def _stage_opens(calc, got) -> Dict[str, Any]:
    """WHAT A STAGE'S FOLDER OPENS (`model/parse.md` § 5.2, `web/results.md`
    § 0.1) -- its newest run's (``got``, `continuation.stage_shown`), as that
    file's row (`runs.file_row`, ``None`` where none), and, where it is the
    calculation's report, the point it opens at (:func:`_report_at`): the
    run's own, or a run of points' point at work's."""
    from ..runs import file_row
    from .points import point_of
    point = None
    if got is not None and got.path is not None:
        if got.reading is not None:
            row, _folder = _at_work(got.reading, Path(got.run))
            point = row["wire"] if row is not None else None
        else:
            pt = point_of(calc, got.run)
            point = pt.to_wire() if pt is not None else None
    path = str(got.path) if got is not None and got.path is not None else None
    return {"opens": file_row(path) if path is not None else None,
            **_report_at(calc, path, point)}


def points_view(calc, run) -> Dict[str, Any]:
    """A RUN OF POINTS, AS A READER SEES IT (`architecture.md` § 3.2,
    `web/results.md` § 3a) -- ``{state, detail, at_work, opens}``: its
    state and its count in the kind's words; **the point at work**
    (:func:`_at_work`) -- its point in its one wire form, its folder, its
    record (the run door's `record_of`) and the row of the file its folder
    opens; and **what the run opens** (:func:`_run_opens`).  Every path
    whole; the run read once (`continuation.points_shown`)."""
    from ..identity import stage_name
    run = Path(run)
    return _points_as_read(
        run, points_shown(calc, stage_name(where(run).stage), run))


def _points_as_read(run: Path, reading: PointsReading) -> Dict[str, Any]:
    """:func:`points_view` of a run whose reading the caller holds -- its
    own folder's, and its stage's (:func:`stage_view`)."""
    from ..runs import file_row, openable, record_of, run_of
    row, folder = _at_work(reading, run)
    at_work, at_opens = None, None
    if row is not None:
        ran = run_of(folder)
        at_opens, _trail = openable(folder)
        at_work = {"point": row["wire"], "dir": str(folder),
                   "record": record_of(ran) if ran is not None else None,
                   "opens": file_row(at_opens) if at_opens else None}
    return {"state": reading.state, "detail": reading.detail,
            "at_work": at_work, "opens": _run_opens(run, at_opens)}


def _run_row(calc, n: int, folder: Path, point, *, state, detail,
             converged, opens: Optional[str], copied: Optional[str],
             opens_at=None, ran=None,
             came: Optional[str] = None,
             start_unread: Optional[str] = None) -> Dict[str, Any]:
    """One row of the ladder's every run (`web/results.md` § 2.4): the run,
    its point in its one wire form (``None``: every field ``null``), its
    folder, state, detail and verdict, the file it opens (``opens``, the
    caller's answer), whether that is its calculation's report
    (``opens_report``) and the point it opens it at (``opens_at``, its own
    unless the caller names the point at work's), the deck its run read and
    the check written before it -- through the run door (``ran``, its
    `Run`, or a point's `runs.PointFiles`), every path whole -- what it is a copy of (``copied``, the
    caller's reading, :func:`_copied`) or, where a run's record of it does
    not read, the reader's words (``start_unread``), and where it came from
    in the one composer's words (``came``: a run, the run it continued
    from; a point, the point it was taken over from -- `job-system.md`
    § 5.4)."""
    deck, report = (ran.deck, ran.report) if ran is not None else (None,
                                                                   None)
    return {"run": attempt_name(n),
            **(point if point is not None
               else dict.fromkeys(("frame", "of", "bias_v"))),
            "dir": str(folder), "state": state, "detail": detail,
            "converged": converged,
            "opens": opens,
            **_report_at(calc, opens,
                         opens_at if opens_at is not None else point),
            "deck": str(deck) if deck is not None else None,
            "validation": str(report) if report is not None else None,
            # A RUN COPIED IN from the finished calculation this one reuses,
            # named by what it is a copy of (`engines/transport-reuse.md`), and
            # said so of a run, never of a point (`job-system.md` § 5.4).
            "copied_from": copied,
            "copied_said": (copied_in_said(copied)
                            if copied and attempt_index(folder.name) is not None
                            else None),
            # ITS RECORD OF IT NOT READ, in the reader's words, beside its
            # state -- *copied in from* left blank.
            "start_unread": start_unread,
            "came_from": came}


def _continued_said(run_dir: Path) -> Optional[str]:
    """*continued from* the run ``run_dir``'s launch record names, said by
    the one composer's word (`runrecord.CONTINUED_FROM`) -- ``None`` where
    it continued from none, or its record does not read (its state says
    so)."""
    from ..runrecord import read_continued_from
    try:
        src = read_continued_from(run_dir)
    except LaunchRecordError:
        return None
    return f"{CONTINUED_FROM} {src}" if src is not None else None


def every_run(calc, st: StageStatus) -> List[Dict[str, Any]]:
    """EVERY RUN OF A STAGE, each with its own state -- the root's bird's-eye
    (`web/results.md` § 2.4): each attempt in order, read as `status` reads
    a run -- a run of points (`calcdirs.Where.of_points`) as the run it is,
    its own row first (its state and count, what it opens and the point it
    opens a report at, :func:`_run_opens`), then each of its points, from
    the same reading's rows and the files its folder holds by their names
    (`runs.points_files`); any other run by the run door
    (`runs.state_of`), its point where it has one (`points.point_of`: a
    transmission run once).  **A run is read once per answer**
    (`architecture.md` § 3.2): the stage's newest run is the stage row's
    own answer (``st.got``, `continuation.stage_shown`), in the run's own
    words where it is not launched.  ``[]`` for a stage nothing has
    prepared."""
    from ..calcdirs import RunPlace
    from ..runs import openable, points_files, run_of, state_of
    from .points import point_of
    if not st.dir:
        return []
    stage_dir = Path(calc.base) / st.dir
    newest = st.got
    rows: List[Dict[str, Any]] = []
    for n in attempts_in(stage_dir):
        run_dir = attempt_dir(stage_dir, n)
        mine = (newest is not None and newest.run is not None
                and Path(newest.run).name == run_dir.name)
        if where(run_dir).of_points:
            # THE STAGE ROW'S OWN READING for its newest run -- its state
            # whole; its detail the run's own words where the ready door
            # worded a run not launched for its launch.
            reading = (dataclasses.replace(
                newest.reading, detail=pending_words(run_dir))
                if mine and newest.reading.state == "pending"
                else newest.reading if mine
                else points_shown(calc, st.ref.name, run_dir))
            place = RunPlace.of(run_dir)
            # WHAT EACH POINT'S FOLDER OPENS, once a run -- the point at
            # work's the run's own until its root holds a result.
            files = points_files(run_dir, [r["rel"] for r in reading.rows
                                           if r["opened"]])
            row, _folder = _at_work(reading, run_dir)
            copied, unread = _copied(calc.base, run_dir)
            # WHAT IT CONVERGED, by the one rule its stage row says it with
            # (`job-system.md`, rule 4: one door).
            rows.append(_run_row(
                calc, n, run_dir, None, state=reading.state,
                detail=reading.detail,
                converged=reading.converged(calc.task, st.ref.name),
                opens=_run_opens(run_dir, files[row["rel"]].opens
                                 if row is not None and row["rel"] in files
                                 else None),
                copied=copied, start_unread=unread,
                opens_at=row["wire"] if row is not None else None,
                came=_continued_said(run_dir)))
            for r in reading.rows:
                if not r["opened"]:
                    continue
                folder = place.point(r["rel"])
                rows.append(_run_row(
                    calc, n, folder, r["wire"], state=r["state"],
                    detail=r["detail"] if r["done"] else r["why"],
                    converged=r["verdict_words"],
                    opens=files[r["rel"]].opens,
                    copied=r["copied_from"], ran=files[r["rel"]],
                    # A POINT TAKEN OVER, marked so (§ 5.4).
                    came=r["came_from"] if r.get("taken_from") else None))
            continue
        ran = run_of(run_dir)
        if ran is None:
            continue
        # THE STAGE ROW'S OWN ANSWER for its newest run -- the run door's
        # state it was read with (``status``); any other, read here.
        got = (newest.status if mine and newest.status is not None
               else state_of(ran))
        pt = point_of(calc, run_dir)
        copied, unread = _copied(calc.base, run_dir)
        rows.append(_run_row(calc, n, run_dir,
                             pt.to_wire() if pt is not None else None,
                             state=got.state, detail=got.detail,
                             converged=got.converged_words,
                             opens=openable(run_dir)[0],
                             copied=copied, start_unread=unread, ran=ran,
                             came=_continued_said(run_dir)))
    return rows


def ladder_view(calc, *, state=None, lines: bool = True) -> Dict[str, Any]:
    """A CALCULATION'S LADDER, as a reader sees it (`web/results.md` § 2.4)
    -- the status door's one wire form (`JobSetStatus.to_dict`), the next
    step included, and under each stage EVERY RUN of it (:func:`every_run`),
    each run's points read once; a stage whose runs do not list says why on
    its row (``runs_unread``), the other stages kept.  ``state``, the ready
    door's answer where the caller read it already.  ``lines``, the view
    that shows each stage's line -- the Results tab's -- composes it here,
    and only here, from the row's answer (``StageStatus.got``, never read
    again): ``result_line`` and ``no_result`` by the one composer
    (:func:`stage_line`), what the stage's folder opens
    (:func:`_stage_opens`), ``folder``, that folder whole, and ``plugins``, what the run's
    plugins could not do (:func:`plugins_said`); a view that shows none of
    them -- Task setup's -- asks without."""
    status = jobset_status(calc, state=state)
    ladder = status.to_dict()
    for row, st in zip(ladder["stages"], status.stages):
        if lines:
            got = st.got
            row["result_line"], row["no_result"] = (
                stage_line(calc, got) if got is not None else (None, None))
            row.update(_stage_opens(calc, got),
                       folder=(str(Path(calc.base) / st.dir) if st.dir
                               else None))
            row["plugins"] = plugins_said(got)
        try:
            row["runs"] = every_run(calc, st)
        except (OSError, ValueError) as exc:
            row["runs"], row["runs_unread"] = [], str(exc)
    return ladder


def stage_view(calc, stage: str) -> Dict[str, Any]:
    """A STAGE'S FOLDER, AS A READER SEES IT (`web/results.md` § 0.1;
    `architecture.md` § 3.2) -- ``{run, state, detail, opens, opens_report,
    opens_at, record, points, no_result}``: its newest run
    (`continuation.stage_shown`, read once), that run's state and detail,
    what it opens (:func:`_stage_opens`), the newest run's own view -- a run
    of one's ``record``, through `runs.record_of(run, status=got.status)`; a
    run of points' ``points``, as its own folder shows it
    (:func:`points_view`), from the same reading -- and, where its result
    is missing, its pair's sentence why (:func:`stage_line`, its line not
    composed: the view shows none).  Every path whole; ``run`` ``None`` for
    a stage with no run yet."""
    from ..runs import record_of, run_of
    got = stage_shown(calc, stage)
    record = points = None
    if got.reading is not None:
        points = _points_as_read(Path(got.run), got.reading)
    elif got.run is not None:
        ran = run_of(got.run)
        record = (record_of(ran, status=got.status) if ran is not None
                  else None)
    why = stage_line(calc, got, line=False)[1]
    return {"run": str(got.run) if got.run is not None else None,
            "state": got.state, "detail": got.detail,
            **_stage_opens(calc, got),
            "record": record, "points": points, "no_result": why}


def views_of(folder) -> Dict[str, Any]:
    """THE VIEWS A FOLDER IS READ WITH (`architecture.md` § 3.2,
    `model/parse.md` § 5.2) -- ``{ladder, points, point, stage}``, what is
    asked of a folder beyond its own answer (`runs.folder_answer`), by what
    it is (`calcdirs.where`): at a calculation's root its **ladder**
    (:func:`ladder_view`); at a stage's folder, **the stage's result**
    (:func:`stage_view`); at a run of points' root and each of its points'
    folders, the **run of points' view** (:func:`points_view`); at a folder
    of a rung with points, **the point it is** (`points.point_of`), in its
    one wire form; each ``None`` elsewhere.  The calculation is opened once
    for the views (`calculation.open`), and a run of points' points are
    read once per answer; the run door places each folder it is handed by
    itself.  What does not read is said where the view would be, in its reader's words: a
    calculation that does not open, or a ladder whose records do not --
    ``{"unread": ...}`` for the ladder, the view ``unreadable``, a stage's
    words its ``no_result``, which its folder's card says."""
    from .. import calcdirs
    from ..calculation import open as open_calculation
    from ..persist import FileRefused
    from .points import point_of
    out: Dict[str, Any] = {"ladder": None, "points": None, "point": None,
                           "stage": None}
    folder = Path(folder)
    at = calcdirs.where(folder)
    if at.root is None:
        return out
    of_points = (at.run_folder is not None and at.trial is None
                 and at.what in (calcdirs.ATTEMPT, calcdirs.POINT)
                 and calcdirs.where(at.run_folder).of_points)
    # WHAT ITS READERS REFUSE -- a file that does not read, whatever its own
    # type (`persist.FileRefused`: the calculation's copy of its machine's
    # record among them) -- said where the view would be; a defect in this
    # code is not one of them.
    try:
        calc = open_calculation(at.root)
    except (OSError, ValueError, FileRefused) as exc:
        if at.what == calcdirs.CALCULATION:
            out["ladder"] = {"unread": str(exc)}
        if of_points:
            out["points"] = {"state": "unreadable", "detail": str(exc),
                             "at_work": None, "opens": None}
        return out
    if at.what == calcdirs.CALCULATION:
        try:
            out["ladder"] = ladder_view(calc)
        except (OSError, ValueError, FileRefused) as exc:
            out["ladder"] = {"unread": str(exc)}
    if at.what == calcdirs.STAGE:
        from ..identity import stage_name
        try:
            out["stage"] = stage_view(calc, stage_name(at.stage))
        except (OSError, ValueError, FileRefused) as exc:
            out["stage"] = {"run": None, "state": "unreadable",
                            "detail": str(exc), "opens": None,
                            "opens_report": False, "opens_at": None,
                            "record": None, "points": None,
                            "no_result": str(exc)}
    if of_points:
        out["points"] = points_view(calc, at.run_folder)
    pt = point_of(calc, folder)
    out["point"] = pt.to_wire() if pt is not None else None
    return out


@dataclasses.dataclass(frozen=True)
class RunReading:
    """THE RUN OF POINTS A FILE BELONGS TO, read once
    (:func:`run_reading`): its stage's name, its folder, its reading as it
    is shown (`continuation.points_shown`) and the calculation it was read in, opened
    once (``None`` where its records do not read)."""
    stage: str
    run: Path
    reading: Any
    calc: Any = None


def run_reading(path) -> Optional[RunReading]:
    """THE ONE READING OF THE RUN OF POINTS THE FILE OR FOLDER AT ``path``
    BELONGS TO -- the run at whose root it lies, or in a folder below it,
    one of its calls' -- what :func:`run_answer` composes its
    answer from, what the Spectra page's load hands the weights it serves
    (`spectra.raman_stages.weights_of`) and the views of a result named by
    its file (`vibration_frames.result_file_of`), so the run is read once
    per answer (`execution/runs-of-points.md` § 6).  ``run`` the run's
    folder as the calculation's records place it (`calcdirs.Where`'s
    ``run_folder``), absolute whatever path named the file.  ``None`` for a
    file in no run of points; a calculation whose records do not read
    reads *unreadable*, in its reader's words."""
    from ..calculation import open as open_calculation
    from ..identity import stage_name
    p = Path(path)
    run = where(p if p.is_dir() else p.parent).run_folder
    at = where(run) if run is not None else None
    if at is None or at.root is None or not at.of_points:
        return None
    stage = stage_name(at.stage)
    try:
        calc = open_calculation(at.root)
    except (OSError, ValueError) as exc:
        return RunReading(stage, run, PointsReading("unreadable", str(exc)))
    return RunReading(stage, run, points_shown(calc, stage, run), calc)


def run_answer(path, *, reading=None) -> Optional[Dict[str, Any]]:
    """``{state, detail, completeness, its_run_words, live,
    engine_elapsed_s}`` -- HOW THE
    RUN THE FILE AT ``path`` BELONGS TO IS DOING, for a viewer that follows it
    (`web/results.md` § 4.1): a run's file by the run door (`runs.state_of`,
    asked with its launch record: one that does not read is ``unreadable``,
    its file named), a file of a run of points no call's own by the run's
    one reading (:func:`run_reading`; `continuation.points_shown` -- its
    state, its points'); ``completeness`` what its result is fit for
    (`job.completeness_of`) and ``its_run_words`` the state said beside the
    file (`job.its_run_words`), which a page reads and draws.
    ``live`` -- `job.LIVE_STATES` -- is what the viewer follows; once ended
    (`job.FINAL_STATES`), the run's own length, its engine's wall from
    launch to exit its record states (`record.ENGINE_WALL`, the Run panel's), else
    ``None`` -- as for a run of points' root, which has no record.  ``None``
    for a file of no run of ours, as for an upload: nothing is asked of a
    folder no calculation claims (`model/parse.md` § 5).  A viewer names a
    file, never a calculation: a run of points' is opened here, once,
    through its door (`calculation.open`, A16) -- one whose records do not
    read is ``unreadable``, in its reader's words, as :func:`views_of`
    says it (`web/results.md` § 4.1).  ``reading`` the run of points'
    reading (`continuation.points_shown`, a :class:`RunReading`'s
    ``reading``), where the caller read it already -- the answer then that
    run's, a file in one of its calls' folders too: a result file read in
    its run (`vibration_frames.result_in_its_run`, which the Spectra page's
    load and a script's views and export ask, the answer kept on the named
    result), whose result is its run of points', at the run's root
    (`engines/vibration-frames.md` § 1)."""
    from ..parse.dirs.record import ENGINE_WALL
    from ..runs import record_of, run_of, state_of
    run = run_of(path) if reading is None else None
    took = None
    if run is None:
        if reading is None:
            of_points = run_reading(path)
            reading = of_points.reading if of_points is not None else None
        if reading is None:
            return None
        state, detail = reading.state, reading.detail
    else:
        st = state_of(run)
        state, detail = st.state, st.detail
        if state in FINAL_STATES:
            # AN ENDED RUN'S OWN LENGTH -- its record's, the field alone.
            took = record_of(run, status=st, fields=(ENGINE_WALL,)) or {}
            for key in ENGINE_WALL.split("."):
                took = took.get(key) if isinstance(took, dict) else None
    return {"state": state, "detail": detail,
            "completeness": completeness_of(state),
            "its_run_words": its_run_words(state, detail),
            "live": state in LIVE_STATES, "engine_elapsed_s": took}


#: EARLIER RUNS' PARSES, kept with their mtimes (`web/trajectory.md` § 7):
#: a call continued over runs joins them at every parse of the run opened,
#: and they no longer change.
_PART_PARSES: Dict[str, Tuple[float, Any]] = {}


def _part_parse(output: Path):
    """``output``'s parse by the registry, kept while its mtime holds."""
    from ..parse import detect
    key, mtime = str(output), output.stat().st_mtime
    kept = _PART_PARSES.get(key)
    if kept is None or kept[0] != mtime:
        kept = (mtime, detect(output).parse(str(output)))
        _PART_PARSES[key] = kept
    return kept[1]


def point_steps(output, traj) -> Tuple[Any, Optional[str]]:
    """THE STEPS OF THE POINT ``output`` IS THE OUTPUT OF, read across the
    runs its steps are read across (`web/trajectory.md` § 4): ``(traj,
    said)`` -- ``traj`` the file's own parse, joined, where its kind's
    declaration says its steps are read across runs
    (`points.PointsOf.parts_of`: a SIESTA
    force-constant call continued over runs), with each earlier run's steps
    it gives, then the opened run's own after its reference step -- which is
    a frame only while it is in flight -- every step numbered as the call's;
    the rest of the reading the opened run's own.  ``said`` the status
    line's sentence, *steps 0–48 from 01_freq/run-0/fc; the rest this
    run's*, or of a call taken over every run's, *steps 0–48 from
    01_freq/run-0/fc, 49–72 from 01_freq/run-1/fc*; ``None``, and ``traj``
    as it is, for a file read alone.  The one view the watch route and a
    notebook's `read_steps` ask."""
    from ..parse.errors import ParseError
    from ..runrecord import RunRef
    from ..runs import run_of
    from .points import points_of
    output = Path(output)
    folder = output.parent.resolve()
    run = run_of(output)
    root = run.place.root if run is not None else None
    declared = points_of(run.place.task) if run is not None else None
    if declared is None or root is None:
        return traj, None
    frames, said, rest = [], [], None
    try:
        parts = declared.parts_of(folder)
        for part in parts if len(parts) > 1 else ():
            if part.folder == folder:
                own = traj.frames[part.first:]
                if not own and traj.frames and traj.frames[0].in_progress:
                    # ITS OWN REFERENCE IN FLIGHT: the call's next step.
                    own = traj.frames[:1]
                frames += own
                if own:
                    rest = "the rest this run's"
                continue
            if part.output is None:
                # A RUN OF THE CALL THAT PRINTED NOTHING: the file alone.
                return traj, None
            got = _part_parse(part.output).frames[part.first:part.stop]
            said.append(("steps " if not said else "")
                        + f"{len(frames)}–{len(frames) + len(got) - 1} "
                        f"from {RunRef.at(Path(root).resolve(), part.folder)}")
            frames += got
    except (OSError, ValueError, ParseError):
        # A RUN OF THE CALL THAT DOES NOT READ: the file alone.
        return traj, None
    if not (said or rest):
        return traj, None
    joined = [dataclasses.replace(f, step_index=k)
              for k, f in enumerate(frames)]
    return (dataclasses.replace(traj, frames=joined),
            ", ".join(said) + (f"; {rest}" if rest else ""))


def _copied(base, run: Path) -> Tuple[Optional[str], Optional[str]]:
    """``(copy, unread)`` -- what ``run`` is a copy of
    (`runrecord.copied_of`), or ``None``; and, where its record of it does
    not read, the reader's words, *copied in from* left blank -- each said
    in a field of its own on its row (`engines/transport-results.md`, as the
    transport record says ``unreadable``)."""
    from ..runrecord import copied_of
    try:
        return copied_of(base, run), None
    except LaunchRecordError as exc:
        return None, str(exc)


def _sweep_status(calc, job, *, got, columns: dict) -> "StageStatus":
    """A RUN OF POINTS' row (`engines/transport.md` § 2a.11): its latest
    run's one reading, ``got`` -- the stage's answer
    (`continuation.stage_shown`), read once: ``pending`` before it is
    launched; while launched, ``running`` while a point runs, ``finished``
    once every point is done, ``queued`` when nothing has run yet, else
    ``failed`` -- and its points, each by its own word
    (`runpoints.state_word`) and where it came from; ``columns``, the
    stage's own (:func:`_job_status`)."""
    base, run = calc.base, Path(got.run)
    reading = got.reading
    # WHAT IT WILL RUN, where its kind knows it before its run plans it --
    # a Refine Raman stage not launched, or launched taking the force
    # constants over and its job not yet planning: its optical calls, each
    # with its turn -- by the one door to a stage's points
    # (`continuation.stage_rows`; `engines/vibration-raman.md` § 3.2), handed
    # this reading; a run whose record does not read keeps its own *unreadable*
    # row (`job-system.md`, *The next step*).
    from .continuation import stage_rows
    to_come = (list(stage_rows(calc, job.name, run=run,
                               reading=reading).to_come)
               if reading.state != "unreadable" else [])
    copied, unread = _copied(base, run)
    return StageStatus(
        state=reading.state, detail=reading.detail,
        converged=got.converged,
        attempt=run.name, launch=reading.launch, points=list(reading.rows),
        to_come=to_come,
        gathered=gathered_lines(run), copied_from=copied,
        start_unread=unread, **columns)


def _job_status(calc, job, *, dirs, refs, ask) -> StageStatus:
    """One prepared job's status, read from where its runs are -- its
    newest run read once, through the one answer to *this stage's result*,
    ``ask``: as it is shown (`continuation.stage_shown`), or from its files
    (`continuation.stage_result`) (`web/results.md` § 2.4) -- a run of
    points' row (:func:`_sweep_status`) or one run's
    (:func:`_one_run_status`), the answer kept on the row (``got``) for
    the view that shows its line and what it opens (:func:`ladder_view`),
    which a status composes neither of; its scratch folder's line
    (:func:`_scratch_line`) and a queued row's standing
    (`runs.standing_of`, `running-a-job.md` § 4.2) asked the same way for
    both.  A job with no run open is *pending*: its launch refuses it,
    naming the way on (R-L28)."""
    base = Path(calc.base)
    d = base / dirs[job.name]
    # WHAT THE STAGE IS -- the plan's own columns, and its runs: every
    # row's, whatever its run says, read per stage by `status <stage>`
    # (`job-system.md` § 5.3).
    columns = dict(ref=refs[job.name], dir=d.name, attempts=attempts_in(d),
                   script=str(job.script),
                   carries=[w.name for w in job.warm],
                   resources=resources_text(job.resources))
    # WHERE the run happened, asked of the layer that decides layout -- the
    # stage's latest run (project-layout.md § 1.5a).
    run = latest_attempt(d)
    if run is None:
        return StageStatus(state="pending", detail="", **columns)
    # ITS NEWEST RUN, READ ONCE: its state from one answer, kept on the row
    # -- no run read twice in one answer (`web/results.md` § 2.4).
    got = ask(calc, job.name)
    # WHAT THE RUN IS, its folder's answer (`calcdirs.where`): a run of
    # points' root, or one run -- as every reader of a run asks it
    # (`continuation.read_run`).
    row = (_sweep_status(calc, job, got=got, columns=columns)
           if got.reading is not None else
           _one_run_status(calc, job, got=got, columns=columns))
    row = dataclasses.replace(
        row, scratch=_scratch_line(
            calc, job, d, run if row.launch else None, row.attempts,
            going=row.state in LIVE_STATES),
        got=got)
    if row.state != "queued":
        return row
    from ..runs import standing_of
    return dataclasses.replace(row, standing=standing_of(row.launch, base))


def _one_run_status(calc, job, *, got, columns: dict) -> StageStatus:
    """One run's row: the stage's newest run, ``got`` -- its answer through
    the one door (`continuation.stage_result`: `runs.concluded`, which asks
    the scheduler once where it can, `running-a-job.md` § 4.2) -- never read
    again; ``columns``, the stage's own (:func:`_job_status`).  Its files
    are its stage's names (`naming.run_names`), each named once in its run
    (`project-layout.md` § 1.6.1) -- the label this job's, not the
    jobset's: a trial is relabelled with its point."""
    base, names = Path(calc.base), run_names(calc.jobset, job)
    run = Path(got.run)
    state, detail = got.state, got.detail
    # ITS LAUNCH RECORD, where it reads -- an older molbuilder's run is
    # unreadable by its files' names, its record whole.
    try:
        launch = launch_record(run)
    except LaunchRecordError:
        launch = None
    if state == "pending":
        detail = pending_words(run, detail)
    copied, unread = _copied(base, run)
    return StageStatus(
        state=state, detail=detail,
        converged=got.converged, attempt=run.name,
        launch=launch,
        # THE SAME LABEL THE STATE WAS READ WITH -- the stage's names'.
        warm_files=_warm_present(
            run, names.label, calc.jobset.engine,
            str(calc.task.calculation) if calc.task is not None else None,
            base),
        # WHAT THE RUN GATHERED (a transport rung), beside what it declares.
        gathered=gathered_lines(run),
        copied_from=copied, start_unread=unread,
        **columns)


def stage_line(calc, got, *, line: bool = True
               ) -> Tuple[Optional[str], Optional[str]]:
    """A STAGE'S LINE -- ``(result_line, no_result)``, each ``None`` where
    it is not asked (`web/results.md` § 2.4, *Which of the two is asked*;
    `execution/architecture.md` § 3.2): from the stage's newest run as it is
    shown, ``got`` (`continuation.stage_shown`), never read again -- its
    pair's ``result_line`` over the facts the run's summary holds
    (`run_plugins.read_summary`); where there are none, or that line answers
    ``None``, its pair's ``no_result`` sentence, for a pair that declares
    one, which answers ``None`` where the run holds its result; a stage with
    no run, or a set with no description beside it (a benchmark's), neither.
    A run prepared before runs had a summary is asked its facts from its own
    files (`run_plugins.facts_of`).  ``line`` ``False`` for a view that shows
    no line -- the stage's view: its ``no_result`` alone.  The one composer,
    so which of the two is asked is judged in one place: the ladder view's
    row, the stage's view and the `consolidate` verb ask it.  Facts that do
    not read say neither: its row opens the file, whose viewer says why."""
    from ..identity import stage_name
    from ..kind_table import kind, part_of
    from ..persist import FileRefused
    from ..run_plugins import facts_of, read_summary
    task = calc.task
    if task is None or got.run is None:
        return None, None
    calculation, engine = str(task.calculation), str(task.engine)
    run = Path(got.run)
    ref = kind(calculation).on(engine).result_facts
    if line and ref is not None and got.state != "pending":
        try:
            held = read_summary(run)
            facts = (held.facts if held is not None else facts_of(
                run, calc.home(stage_name(where(run).stage)).names, ref))
        except (OSError, ValueError, FileRefused):
            return None, None
        compose = part_of(calculation, engine, "result_line")
        said = (compose(calc, got, facts)
                if facts is not None and compose is not None else None)
        if said is not None:
            return said, None
    why = part_of(calculation, engine, "no_result")
    return None, (why(calc, got) if why is not None else None)


def plugins_said(got) -> List[str]:
    """WHAT A RUN'S PLUGINS COULD NOT DO, a sentence each, as its summary
    holds them (`execution/monitor-plugins.md` § 4.1;
    `run_plugins.trouble_said`) -- of ``got``, a stage's newest run: said by
    `status` and the Results tab, in the same words; ``[]`` where nothing
    went wrong, or the run keeps no summary."""
    from ..run_plugins import read_summary, trouble_said
    if got is None or got.run is None:
        return []
    try:
        held = read_summary(got.run)
    except (OSError, ValueError) as exc:
        return [str(exc)]
    return [trouble_said(t) for t in held.troubles] if held is not None else []


def _scratch_line(calc, job, stage_dir, run_dir, attempts, *,
                  going: bool) -> Optional[str]:
    """The line about the scratch folder of a rung that keeps one
    (`Job.scratch_dir`), by the pair's own ``scratch_status`` part (the kind
    table's -- a transport device's lead files): the newest run's --
    ``run_dir`` ``None`` for a stage not launched, which the part answers
    with its estimate; ``going`` whether that run is queued or running --
    and, where the stage has older runs, each older run's after it, newest
    first, those having ended; ``None`` for every other rung.  ``calc`` is
    the calculation this verb opened, handed down whole."""
    task = calc.task
    if task is None or not job.scratch_dir:
        return None
    from ..kind_table import part_of
    status_line = part_of(str(task.calculation), str(task.engine),
                          "scratch_status")
    if status_line is None:
        return None
    from ..paths import attempt_dir
    first = status_line(calc, job.name, stage_dir, run_dir,
                        job.scratch_dir, going=going)
    if run_dir is None or first is None or len(attempts) < 2:
        return first
    newest = max(attempts)
    return "; ".join(
        [f"{attempt_name(newest)}: {first}"]
        + [f"{attempt_name(n)}: "
           + str(status_line(calc, job.name, stage_dir,
                             attempt_dir(Path(stage_dir), n),
                             job.scratch_dir))
           for n in sorted(attempts, reverse=True) if n != newest])


def _not_prepared(ref: StageRef, r) -> StageStatus:
    """A stage the description names and nothing has prepared -- in the
    ready door's words: ``described``, with what its first launch will take,
    or what it waits for before it can be prepared (`ready.readiness`;
    `job-system.md`, *The task*)."""
    return StageStatus(
        ref=ref, dir=None, state=r.state, detail=r.detail, prepared=False,
        takes=list(r.takes), why=r.why, group=r.group)


def jobset_status(calc, *, sweep=None, state=None,
                  from_files: bool = False) -> JobSetStatus:
    """Read the on-disk status of every stage of ``calc`` --
    the calculation as the verb opened it (`calculation.open`, A16): its
    description, template and plan, read once.  ``sweep`` lists a
    benchmark's set of the calculation's instead of its ladder -- its
    trials, from its bench container.  ``state``, the ready door's answer
    (`ready.task_state`) where the caller read it already: one answer reads
    the task once (`architecture.md` § 3.2).  ``from_files``: each run of
    points read from its points' own files (`continuation.read_points`), what
    a record of the calculation is made from, never as a view shows it.

    **The rows are the description's ladder** when a description stands
    beside the set (`job-system.md` § 5.3, 2026-10-01): every stage
    ``task.json`` names, in its order and with its number, the ones nothing
    has prepared yet as the ready door answers them -- so a calculation lists its
    stages before its first prep (``jobset`` is then ``None``), and a ladder
    prepared one stage at a time lists them all.  The Results tab's ladder is
    this answer (`web/results.md` § 2.4).  A benchmark's sweep, with no
    description beside it, lists its own jobs.

    ``first_incomplete`` is the first stage that is not ``finished`` -- the
    stage to resume from; ``None`` (and ``complete=True``) when every stage
    finished."""
    base = Path(calc.base)
    jobset = sweep if sweep is not None else calc.jobset
    task = calc.task if sweep is None else None
    # THE CALCULATION AS THIS STATUS READS IT: its own plan and
    # description, or a benchmark's set alone (`_job_status`).
    view = dataclasses.replace(calc, jobset=jobset, task=task)
    kw = {}
    if jobset is not None:
        kw = {"dirs": job_dir_names(jobset), "refs": stage_refs(jobset),
              "ask": stage_result if from_files else stage_shown}
    stages: List[StageStatus] = []
    if task is not None:
        # ONE KEY for a stage's name, in any case (`JobSet.job`): a stage
        # renamed in case only keeps its prepared job.
        from .naming import described_refs
        from .ready import task_state
        # THE READY DOOR'S ANSWERS, read once -- NO VERDICT: status names the
        # run, not its relaxation, and the table is read far more often than
        # a stage is prepared or launched.
        state = state if state is not None else task_state(calc)
        # THE NUMBERS ARE THE DOOR'S -- what the folders carry (W38 F4), so
        # a row's number is its folder's, not its place in the description.
        for st, ref, r in zip(task.stages, described_refs(base, task),
                              state.stages):
            job = jobset.job(st.name) if jobset is not None else None
            if job is None:
                stages.append(_not_prepared(ref, r))
                continue
            # THE DESCRIPTION'S NAME on its row -- the ladder is the
            # description's, and `status <stage>` finds the row by it -- and
            # what PREP WROTE: the group prep formed it in, never the job
            # request's again (`job-system.md` § 3), what changed since, and
            # the job request's other grouping, a note; a stage never
            # launched, the ready door's words for its launch.
            row = dataclasses.replace(
                _job_status(view, job, **kw), ref=ref, group=job.group,
                changed=list(r.changed),
                uncompared=r.uncompared, regrouped=r.regrouped)
            if not r.launched and row.state == "pending":
                row = dataclasses.replace(row, detail=r.detail,
                                          takes=list(r.takes), why=r.why)
            stages.append(row)
        offer = state.prep_offer
        steps = _steps(calc, state.listed, stages)
    else:
        stages = [_job_status(view, job, **kw) for job in jobset.jobs]
    first = next((s for s in stages if s.state != _DONE), None)
    # A BENCHMARK'S SWEEP is read against the calculation it measures, as
    # its job-set names its trials (`materialize.bench_owner` re-bases a
    # reader standing in the container); its stage is read off where its
    # trials live, so its next step is its own verbs.
    bench_of = None
    if sweep is not None and jobset.jobs:
        from .materialize import bench_stage_of
        bench_of = bench_stage_of(base / kw["dirs"][jobset.jobs[0].name])
    return JobSetStatus(
        name=(jobset.name if jobset is not None else task.label),
        engine=(jobset.engine if jobset is not None else str(task.engine)),
        stages=stages,
        first_incomplete=(first.name if first is not None else None),
        complete=(first is None),
        base=str(base),
        bench_of=bench_of,
        offer=(offer if task is not None else []),
        steps=(steps if task is not None else []),
    )


def unreadable_status(calc, words: str) -> JobSetStatus:
    """THE STATUS DOOR'S ANSWER WHEN A FILE IT READS DOES NOT READ -- the
    calculation's copy of its machine's record among them, which the next
    step's launch lines are composed from (`commands.modes_taken`):
    every stage of the description *unreadable*, in that file's ``words``,
    no next step -- for a view that opens the calculation all the same and
    says the file where each stage's state would be, a gentler door by
    design (`job-contracts.md` § 6.1): the transport report
    (`transport.record.collect_record`).  :func:`jobset_status` itself
    refuses, so a command says the file at its edge."""
    from .naming import described_refs
    base, task = Path(calc.base), calc.task
    stages = [StageStatus(ref=ref, dir=None, state="unreadable",
                          detail=words)
              for ref in described_refs(base, task)]
    return JobSetStatus(
        name=task.label, engine=str(task.engine), stages=stages,
        first_incomplete=(stages[0].name if stages else None),
        complete=not stages, base=str(base))


#: A RUN'S STATES that leave its group needing a launch again
#: (`running-a-job.md` § 4.2).
_ENDED_BADLY = ("failed", "unreadable")


def _every_group_finished(steps: List[GroupStep]) -> bool:
    """Whether every group of the next step is *finished* -- THE RULE the
    task's line says it by (`JobSetStatus.stands`), and the next step names
    `summarize task` by where no group has something to pick
    (:func:`_steps`)."""
    return bool(steps) and all(s.state == _DONE for s in steps)


def _modes(base) -> List[str]:
    """THE MODES A ROW MAY BE LAUNCHED IN FROM A PAGE (`job-system.md`, *The
    next step*), for a row *ready to launch* and a *failed* row whose line
    launches its stage again: the modes its machine takes
    (`commands.modes_taken`) -- none for a calculation set to another
    machine (`commands.launches_here`), launched there."""
    from .commands import launches_here, modes_taken
    return list(modes_taken(base)) if launches_here(base) else []


def _steps(calc, groups, rows: List[StageStatus]) -> List[GroupStep]:
    """THE NEXT STEP (`job-system.md`, *The task*, *The next step*): every
    group of ``calc``, in its order, its state read off its members' rows
    (``rows``, the run doors' answers) and the ready door's group
    (``groups``, `ready.GroupAnswer`), the first row of the contract's table
    that applies, its lines composed by `commands`; a job prep formed then
    says what is not as prepared after its step, never in its step's place
    (:func:`_noted`).  The first group not finished is the next step -- or
    a finished one with something to pick, its step a launch again
    (:func:`_to_pick`; `runs-of-points.md` § 1.2, rule 10); with every
    group finished and none to pick, the last names `summarize task` where
    the task's result gathers its stages (`summarize.task_summary`)."""
    from ..joblist import holding
    from .commands import reason_of, said_lines, summarize_line
    from .ready import way_back
    from .summarize import asked_of, task_summary
    base = Path(calc.base)
    from ..identity import stage_key
    by = {stage_key(s.name): s for s in rows}
    out: List[GroupStep] = []
    quiet: List[bool] = []       # a member still running, each group's
    to_pick: List[bool] = []     # finished, with something to pick
    for g in groups:
        # ITS MEMBERS' ROWS -- a job prep formed with a stage the
        # description no longer holds has no row of it (*The states*:
        # removed, not listed).
        members = [by[stage_key(m)] for m in g.members
                   if stage_key(m) in by]
        n = g.number
        modes: List[str] = []      # launched from a page: ready, or failed
        relaunched: Optional[str] = None   # the failed stage its line launches
        live = next((r for r in members if r.state in LIVE_STATES), None)
        bad = next((r for r in members if r.state in _ENDED_BADLY), None)
        if not g.formed or (not g.launched and not g.prepared
                            and not g.members_changed):
            # STAGES NO PREP HAS FORMED A JOB OF -- the job request's group
            # they are in: its prep, with every group it needs
            # (`GroupAnswer.prep_with`), or what it waits for first.  OR A
            # JOB PREP FORMED, NEVER LAUNCHED, WITH A MEMBER NOT PREPARED --
            # a stage removed, its row dropped by a later prep, then
            # described again (*The states*: removed -> described): the prep
            # of its members' groups now forms the job again
            # (`commands.prep_of`).  A job still holding a stage removed is
            # the table's first row, not this one (*The next step*: the
            # first row that applies) -- the `members_changed` branch below.
            prep = (prep_of(g.members, calc=calc) if g.formed else
                    prep_group_lines(g.prep_with or [n], base=base))
            step = (("not prepared", g.said, prep)
                    if g.preparable else
                    ("waits", "waits before it can be prepared: "
                     + reason_of(g.why or ""), []))
        elif g.members_changed:
            # A JOB HOLDING A STAGE THE DESCRIPTION NO LONGER HOLDS: offered
            # by no verb, its way on its own (`ready.left_the_description`).
            step = ("changed", reason_of(g.members_changed),
                    said_lines(g.members_changed)[1:])
        elif g.held is not None:
            # A GROUP A SEQUENCE STILL GOING HOLDS, not launched by it yet --
            # launched before or not (`job-system.md` § 6.0, *A sequence of
            # groups*): that job's to launch, whatever changed
            # since its prep (R-P23 refuses its prep).
            step = ("in a job", f"{g.said} ({g.held[2]})",
                    [jobs_as_typed("status")])
        elif not g.launched:
            # PREPARED BY ANOTHER MOLBUILDER: said, the launch sending what
            # it wrote (`job-system.md` § 6.0).
            # A WAIT ONLY ITS OWN PREP CLEARS -- a member prepared to
            # continue from a stage since removed, or by an older molbuilder
            # (`Calculation.older_prep`) -- carries that prep's line; any
            # other wait is the run's it builds on, whose group's step moves
            # it (`job-system.md`, *The next step*).
            modes = _modes(base) if g.launchable else []
            step = (("ready",
                     ready_words(g.prepared_by),
                     launch_lines(TASK, base=base, groups=[n]))
                    if g.launchable else
                    ("waiting", "waits for: " + reason_of(g.why or ""),
                     said_lines(g.why)[1:]
                     if any(a.blocked in ITS_PREP_CLEARS for a in g.answers)
                     else []))
        else:
            opened = next((r for r in members if r.state == "pending"), None)
            odd = next((r for r in members if r.state != _DONE), None)
            if live is not None:
                # THE JOB THAT HOLDS ITS RUN, launched from this machine
                # (`joblist.holding`), named with the lines that act on it
                # (`job-system.md` § 6.0a) -- its stop, but for a run waited
                # on at its terminal, stopped there; one sent from elsewhere,
                # the words alone.
                ran = launched_run(calc, calc.job(live.name))
                holder = next(iter(holding(base, ran) if ran is not None
                                   else ()), None)
                step = (live.state,
                        f"{live.state}"
                        + (f" in job {holder.id}" if holder else "")
                        + ", let it finish",
                        ([jobs_as_typed("status")]
                         + ([] if holder.waited_on
                            else [jobs_as_typed("stop", holder.id)]))
                        if holder else [command("status", base=base)])
            elif bad is not None and bad.state == "unreadable":
                # A RECORD THAT DOES NOT READ, in its reader's words.
                step = (bad.state, f"{bad.name}: " + reason_of(bad.detail),
                        [])
            elif bad is not None and calc.older_prep(bad.name):
                # LAUNCHED AGAIN IS REFUSED for a job an older molbuilder
                # prepared (`submit`): its prep is the step, with its line
                # (`job-contracts.md` § 6.1b, *Refused at acting*).
                step = (bad.state, f"{bad.state}: {bad.name} -- "
                        f"{calc.older_prep(bad.name)}",
                        prep_of([bad.name], calc=calc))
            elif bad is not None:
                # LAUNCHED AGAIN: a run of points takes over every point
                # done in its latest run (`engines/transport.md` § 2a.11,
                # `engines/vibration-siesta-run.md` § 6); any other stage
                # continues from its own latest run or starts over -- its job's
                # one fact (`Job.relaunch_continues`); a latest run that left
                # nothing to go on from, said so (`job-system.md` § 5.4).
                again = relaunch_said(
                    calc, bad.name, launched_run(calc, calc.job(bad.name)),
                    state=bad.state)
                # ...OR CHANGED FIRST, its way on the one composer's, whole
                # (`ready.way_back`) -- said once: a regrouped note after
                # the step that holds it says it (:func:`_noted`).
                back = way_back(bad.name, calc=calc, launched=True)
                modes, relaunched = _modes(base), bad.name
                step = (bad.state,
                        f"{bad.state}: {bad.name} -- launch it again -- "
                        f"{again}; or, to change it first, as below",
                        launch_lines(TASK, bad.name, base=base)
                        + ([] if g.regrouped and back in g.regrouped
                           else said_lines(back)))
            elif opened is not None and calc.older_prep(opened.name):
                # ITS SEND IS REFUSED for a job an older molbuilder
                # prepared, as its launch again is.
                step = ("pending", f"{opened.name}: "
                        f"{calc.older_prep(opened.name)}",
                        prep_of([opened.name], calc=calc))
            elif opened is not None:
                step = ("pending", f"{opened.name}: {opened.detail}",
                        launch_pending(opened.name, n,
                                       (Path(opened.dir) / opened.attempt
                                        if opened.dir and opened.attempt
                                        else None),
                                       base=base))
            elif odd is None and _to_pick(members) is not None:
                # FINISHED, WITH SOMETHING TO PICK -- its kind's pick asked
                # as a launch again would walk it (`runs-of-points.md`
                # § 1.2, *The kind's pick*, rule 10): not finished for the
                # next step, its step a launch again, the count in its
                # kind's words; the summarize line waits.
                picked = _to_pick(members)
                older = calc.older_prep(picked.name)
                # LAUNCHED AGAIN IS REFUSED for a job an older molbuilder
                # prepared: its prep is the step, as a failed run's is.
                step = ((_DONE, f"{_DONE}: {picked.name} -- {older}",
                         prep_of([picked.name], calc=calc))
                        if older is not None else
                        (_DONE, f"{_DONE}: {picked.name} -- launch it "
                         f"again: {picked.detail}",
                         launch_lines(TASK, picked.name, base=base)))
            elif odd is None:
                # FINISHED, AND ONLY THEN: every member's newest run.
                step = (_DONE, _DONE, [])
            else:
                # ANY OTHER STATE, in its row's words -- never *finished*.
                step = (odd.state,
                        f"{odd.name}: {status_words(odd.state, odd.detail)}", [])
        out.append(GroupStep(group=n, stages=list(g.members), state=step[0],
                             words=step[1], lines=list(step[2]),
                             modes=modes, stage=relaunched))
        quiet.append(live is not None)
        to_pick.append(g.launched and live is None and bad is None
                       and _to_pick(members) is not None)
    first = next((i for i, s in enumerate(out)
                  if s.state != _DONE or to_pick[i]), None)
    if first is not None:
        out[first] = dataclasses.replace(out[first], next=True)
    elif (_every_group_finished(out)
          and (summary := task_summary(calc)) is not None):
        # THE LINE AS IT RUNS, each value only the person knows asked for
        # in words after it (`job-system.md` § 5.3; `summarize.asked_of`).
        out[-1] = dataclasses.replace(
            out[-1], next=True,
            words="finished -- every group has; gather the results",
            lines=[summarize_line(base, asked_of(calc, summary))])
    # EACH JOB PREP FORMED, ITS NOTES AFTER ITS STEP -- the last group's
    # *gather the results* too: never in its step's place (`job-system.md`,
    # *The next step*).
    for i, g in enumerate(groups):
        if g.formed and g.held is None:
            state, words, lines = _noted(
                (out[i].state, out[i].words, out[i].lines), g, calc,
                quiet=quiet[i])
            out[i] = dataclasses.replace(out[i], words=words, lines=lines)
    return out


def _to_pick(members) -> "Optional[StageStatus]":
    """THE FIRST MEMBER WHOSE NEWEST RUN HAS SOMETHING TO PICK -- a point of
    it with a turn, composed as a launch again would walk it
    (`continuation.points_state`; `runs-of-points.md` § 1.2, *The kind's
    pick*, rules 4 and 10) -- or ``None``."""
    return next((r for r in members
                 if any(p.get("turn") is not None for p in r.points or ())),
                None)


def _noted(step, g, calc, *, quiet: bool):
    """A JOB PREP FORMED, ITS NOTES AFTER ITS STEP (`job-system.md`, *Changed
    since prepared*): what changed since its prep -- it launches as
    prepared, or its runs computed it as prepared -- or what could not be
    compared and why, and the job request's other grouping or numbering,
    each with the way to take it (its stages' prep, by the job request's
    groups, `commands.prep_of`; a launched group changed in what it
    computes, started from the beginning, `commands.redo_launched`), never
    in place of its own step.  ``quiet`` -- a member still running -- says
    them without their lines."""
    from .commands import (prep_of, reason_of, redo_launched, said_lines,
                           with_notes)
    from .prepared_with import changed_note, run_card_only
    state, words, lines = step[0], step[1], list(step[2])

    def _and(more: str) -> str:
        return with_notes(words, [more])
    if g.since_prepared:
        words = _and(changed_note(g.since_prepared, launched=g.launched))
        if not quiet:
            lines += (prep_of(g.members, calc=calc)
                      if not g.launched or run_card_only(g.since_prepared)
                      else said_lines(redo_launched(g.members[0],
                                                    calc=calc))[1:])
    elif g.uncompared:
        words = _and(reason_of(g.uncompared))
    if g.regrouped:
        words = _and(reason_of(g.regrouped))
        if not quiet:
            lines += said_lines(g.regrouped)[1:]
    # ONE PREP TAKES BOTH NOTES: a line two of them name is printed once.
    return state, words, list(dict.fromkeys(lines))


def render_steps(status: JobSetStatus) -> str:
    """The next step as the terminal prints it -- after `status`'s table and
    at the end of `launch task` (`job-system.md`, *The task*, *The next
    step*): each group, its stages, its words, and under the next one its
    lines."""
    if not status.steps:
        return ""
    width = max(len(", ".join(g.stages)) for g in status.steps)
    out = ["each group, and what is next:"]
    for g in status.steps:
        out.append(f"  group {g.group}  {', '.join(g.stages):<{width}}  "
                   + (g.words.rstrip(".") + " -- next:" if g.next and g.lines
                      else g.words.rstrip(".") + " -- next" if g.next
                      else g.words))
        if g.next:
            out += [f"           {ln}" for ln in g.lines]
    return "\n".join(out)


def next_step_said(calc) -> str:
    """THE NEXT STEP, read after a launch sent what it sent (`job-system.md`,
    *The task*, *The next step*), as the terminal prints it
    (:func:`render_steps`) -- a status that does not read said, with its
    status line: after the send, said, never a refusal.  The terminal's
    launch prints it; the Jobs tab's Send answers it."""
    from .commands import command
    try:
        return render_steps(jobset_status(calc))
    except (OSError, ValueError, KeyError) as exc:
        return (f"the next step could not be read: {exc}\n    "
                + command("status", base=Path(calc.base)))


def render_status(status: JobSetStatus) -> str:
    """Human-readable status table + each group's next step, the line that
    moves it (`job-system.md`, *The next step*)."""
    lines: List[str] = [
        f"JOB-SET STATUS -- {status.name} ({status.engine})",
        "",
    ]
    # The stage's SEQ, never its row: a row's position is the number
    # `engines/stages.md` R5 forbids as an identifier.  A sweep point
    # has no order, so it prints `-` from the one rule the plan table uses.
    # `attempt` is which run-<n> the row was READ FROM.  Without it the table
    # says "finished" without saying finished *when* -- and after a re-run the
    # difference between run-0 and run-2 is the whole question.  `-` for a
    # stage with no run opened.
    hdr = ("seq", "stage", "group", "attempt", "state", "converged",
           "warm files", "detail")
    rows = [(s.ref.seq_text, s.ref.name,
             str(s.group) if s.group is not None else "-",
             s.attempt or "-", s.state,
             s.converged or "-", ", ".join(s.warm_files) or "-",
             " \u00b7 ".join(
                 part for part in (s.detail, s.scratch,
                                   s.copied_from
                                   and copied_in_said(s.copied_from),
                                   s.start_unread,
                                   *plugins_said(s.got)) if part))
            for s in status.stages]
    lines += table_lines(hdr, rows)
    lines.append("")
    if status.bench_of is not None:
        lines.append(sweep_next(status))
        return "\n".join(lines)
    # THE NEXT STEP, every group's (`_steps`): a described calculation has
    # one for each group, a finished one the summary that gathers it.
    lines.append(render_steps(status))
    return "\n".join(lines)


def sweep_next(status: JobSetStatus) -> str:
    """A benchmark's next step: its own verbs, for the stage it measures, on
    the calculation (`job-system.md` § 7) -- the trials launch together, the
    ones already launched passed over, and what they measured is read back
    once they have run.  Said by `status` on the sweep, and by `summarize
    bench` while a trial has not ended, winner or not."""
    stage, base = status.bench_of, status.base
    read = block([command("summarize", BENCH, stage, base=base)])
    states = {s.state for s in status.stages}
    # A TRIAL WHOSE RUN DOES NOT READ, said by name in its own words --
    # before any launch; never *ended*.
    odd = [s for s in status.stages
           if s.state not in FINAL_STATES + NOT_ENDED_STATES]
    if odd:
        return "; ".join(f"{s.name}: {status_words(s.state, s.detail)}"
                         for s in odd)
    if "pending" in states:
        return ("Trials not launched yet -- launch the sweep (the ones "
                "launched are passed over):\n"
                + block(launch_lines(BENCH, stage, base=base))
                + "\nthen, once they have run, read what they measured:\n"
                + read)
    if states & set(LIVE_STATES):
        return ("Trials queued or running -- let them finish, then read "
                "what they measured:\n" + read)
    return "Every trial has ended -- read what they measured:\n" + read


def render_stage_status(status: JobSetStatus, stage_name: str, *,
                        calc) -> str:
    """One stage, in full — the per-stage form `job-system.md` § 5.3 reserves.

    The table answers *where is this calculation up to*; this answers *what
    this stage is* -- its deck, what it declares, its resources, the plan's
    columns -- and *what happened
    to it*, which is a different question and the one you ask before
    deciding whether to run it again. It is only answerable at all
    because each run is a folder of its own, and its launch is a record
    rather than an inference from an empty folder (§ 1.5, § 1.6).

    Everything printed comes off the :class:`StageStatus` the reader already
    built -- for a stage nothing has prepared, the ready door's answer on
    its row, and its prep from the one rule (`commands.prep_of`) asked of
    ``calc``, the calculation `status` read. Nothing here opens a file — a second reader of the launch
    record would be a second answer to *was this launched?*
    """
    s = next(x for x in status.stages if x.name == stage_name)
    if not s.prepared:
        # WHAT YOU CAN TYPE (`job-system.md` § 5.3): one waiting is told
        # what for, with the commands; one preparable, its group's prep.
        how = ("It waits:\n" + textwrap.indent(s.why, "    ") if s.why else
               "Prep its group:\n"
               + block(prep_of([s.name], calc=calc)
                       if s.group is not None else
                       [command("prep", TASK, base=status.base)])
               + "".join(f"\n      # {t}" for t in s.takes))
        return "\n".join([f"STAGE {s.ref.label} -- {s.state}", "",
                          f"  {s.detail}", "", how])
    rows: List[tuple] = [
        # WHAT THE STAGE IS, before what happened to it -- the plan's columns
        # (`job-system.md` § 5.3).
        ("deck", s.script or "-"),
        # WHAT IT DECLARES, never what was copied -- the plan's column
        # (`STAGE-PLAN.md`, D28): each run's launch record says what it
        # continued from, its points' records what came across.
        ("declares", ", ".join(s.carries) or "-"),
        ("resources", s.resources or "-"),
    ]
    if s.gathered:
        # WHAT THE RUN TOOK from the rungs upstream -- its `.gathered-from`
        # (`engines/transport.md` § 2a.11): the inputs it started from.
        rows.append(("gathered", "; ".join(s.gathered)))

    if s.scratch:
        # ITS SCRATCH FOLDER (a transport device's lead files,
        # `engines/transport.md` § 2a.11): the newest run's, or the size
        # to come.
        rows.append(("scratch", s.scratch))
    runs = ", ".join(attempt_name(n) for n in s.attempts) or "-"
    rows.append(("attempt", f"{s.attempt or '-'}"
                            + (f"   (of {runs})" if len(s.attempts) > 1
                               else "")))
    if s.launch:
        jid = s.launch.get("job_id")
        rows.append(("launched", f"{s.launch.get('mode', '?')}"
                                 + (f" as job {jid}" if jid else "")
                                 + f" at {s.launch.get('launched_at', '?')}"))
        cmd = s.launch.get("command")
        if cmd:
            rows.append(("command", " ".join(cmd)))
        # SAID EVERY TIME (checkpointing.md S3): the run it continued from,
        # its launch record's, for every kind -- or none, said by the one
        # composer (`job-system.md` § 5.4); a run of points' take-overs
        # after it.
        src = s.launch.get("continued_from")
        rows.append((CONTINUED_FROM,
                     # NOTHING SAID while the run's records do not read.
                     "-" if s.state == "unreadable"
                     else src if src else no_run_said(bool(s.gathered))))
    else:
        # NO LAUNCH RECORD READ: not launched where the run is `pending`; a
        # record that does not read, or a folder gone, is said by its state
        # and detail, as prepared-and-not-launched is
        # (`running-a-job.md` § 4.2).
        rows.append(("launched", "no" if s.state == "pending" else "-"))
    if s.copied_from:
        # A RUN COPIED IN from the finished calculation this one reuses
        # (`engines/transport-reuse.md`): a launched run of this one.
        rows.append((COPIED_IN_FROM, s.copied_from))
    elif s.start_unread:
        # ITS RECORD OF IT NOT READ, in the reader's words: *copied in
        # from* left blank.
        rows.append((COPIED_IN_FROM, "-"))
        rows.append(("not read", s.start_unread))
    rows.append(("converged", s.converged or "-"))
    rows.append(("warm files", ", ".join(s.warm_files) or "-"))
    rows.append(("detail", s.detail or "-"))
    for said in plugins_said(s.got):
        rows.append(("plugin", said))
    # CHANGED SINCE PREPARED, a launched stage's too: its runs computed the
    # description as it was (`job-system.md`, *The task*); the way on is
    # its group's step.
    if s.changed:
        rows.append(("changed since prepared",
                     "; ".join(d.said for d in s.changed)))
    elif s.uncompared:
        rows.append(("prepared with", s.uncompared))
    if s.regrouped:
        rows.append(("grouped now", s.regrouped))
    # A SWEEP'S POINTS, one row each (`engines/transport.md` § 2a.11): its
    # own word (`runpoints.state_word`) and why, where it came from in the
    # one composer's words (`runrecord.point_source`), what it alone took --
    # and, for a stage not planned yet, what it will run, the same way.
    from ..runpoints import COMING, state_word
    points = (with_starts(calc, s.got.run, s.points)
              if s.points and s.launch else s.points)
    for p in [*points, *s.to_come]:
        rows.append((f"  {p['point']}",
                     status_words(state_word(p), None if p["done"] else p["why"])
                     + (f"; {p['came_from']}" if p.get("came_from")
                        else f"; {p['start_unread']}" if p.get("start_unread")
                        else "")
                     # WHAT IS TO COME OF IT, its kind's words beside its
                     # turn (`runs-of-points.md` § 1.2, *The kind's pick*,
                     # rule 4): a vibration's weight and place.
                     + (f"; {p[COMING]}" if p.get(COMING) else "")
                     + (f"; took {', '.join(p['took'])}" if p.get("took")
                        else "")))

    # The pad comes off the longest label, never a literal.
    w = max(len(k) for k, _ in rows) + 2
    lines = [f"STAGE {s.ref.label} -- {s.state}", ""]
    lines += [f"  {k.ljust(w)}{v}" for k, v in rows]
    lines.append("")
    lines.append(
        f"Directory: {s.dir}" + (f"/{s.attempt}" if s.attempt else ""))
    if s.why:
        # A PREPARED STAGE THAT WAITS is told what for, with the commands
        # that move it, as one not prepared is (`job-system.md` § 5.3).
        lines += ["", "It waits:", textwrap.indent(s.why, "    ")]
    return "\n".join(lines)


@dataclass(frozen=True)
class JobAnswer:
    """`molbuilder jobs`' answer for one job launched from this machine
    (`job-system.md` § 6.0a): each member ``(stage, run, said)`` -- the
    stage, its run as a record names it, its state in the status door's
    words -- and, for a sequence, the groups it has not launched yet, as the
    job names them (``{"number", "stages"}``); ``unread``, why its
    calculation does not read, when it does not -- which is then all that is
    known of a group off the job's address."""
    members: List[tuple]
    not_reached: List[dict] = field(default_factory=list)
    unread: Optional[str] = None


def job_members(job) -> JobAnswer:
    """THE STATUS DOOR'S ANSWER FOR A JOB, whole (`job-system.md` § 6.0a):
    each member on the job's address, and for a sequence each group it
    launched -- on its address, or by the runs whose launch records name it
    (`ready.sequence_sent`, the one answer) -- then each group it has not
    reached.  A run answers through its own launch record and the one door
    for a run's state whichever kind (`continuation.read_run`): that run,
    never its stage's newest.  The calculation is opened once; one that
    does not read, and a run no longer on disk, are said."""
    from ..calculation import open as open_calculation
    from ..runrecord import RunRef
    from .ready import sequence_sent
    base = Path(job.calculation)
    calc = None
    unread: Optional[str] = None
    try:
        calc = open_calculation(base)
    except (OSError, ValueError, KeyError) as exc:
        unread = f"its calculation does not read: {exc}"
    members = [(stage, m["run"],
                _member_said(calc, unread, RunRef.read(m["run"]).path(base)))
               for stage, m in job.members.items()]
    not_reached: List[dict] = []
    for g in (job.sequence or {}).get("groups", []):
        sent = sequence_sent(calc, g["stages"], job)
        if sent is None:
            not_reached.append(g)
            continue
        # SENT BY THE SEQUENCE, AND NOT ON ITS ADDRESS: listed by its runs
        # (on its address, ``{}``: listed above).
        members += [(stage, str(RunRef.at(calc.base, run)),
                     _member_said(calc, unread, run))
                    for stage, run in sent.items()]
    return JobAnswer(members, not_reached, unread)


def _member_said(calc, unread: Optional[str], run: Path) -> str:
    """One member's state, in the status door's words -- its run's, the
    run in ``run``, read through its launch record's door
    (`runrecord.launch_record`; :func:`job_members`) and the one door for a
    run's state whichever kind (`continuation.read_run`), never chosen by
    hand: that run, never its stage's newest.  A run that is not ours to
    read because a file it is read with does not read -- its calculation's
    description (``unread``), its own record -- is *unreadable*, in that
    file's words (`runs.place_of`'s ``problem``).  Its stage is the one its
    folder lies in (`calcdirs.where`)."""
    from ..identity import stage_name
    from ..runrecord import launch_record
    from ..runs import place_of
    try:
        launched = launch_record(run) is not None
    except LaunchRecordError as exc:
        return status_words("unreadable", str(exc))
    # WHERE ITS RUN'S FOLDER IS (`calcdirs.where`): a run of one never
    # launched is not the run the job sent -- a restore went back past it;
    # a run of points' root reads by its points, launched or not.
    at = where(run)
    if not launched and not at.of_points:
        return "its run is not on disk"
    problem = unread or place_of(run).problem
    if problem:
        return status_words("unreadable", problem)
    if at.stage is None:
        return "its launch record names no run of ours"
    try:
        _c, state, _v, detail = read_run(calc, stage_name(at.stage), run,
                                         shown=True)
    except unreadable() as exc:
        # A RECORD IT IS READ WITH THAT DOES NOT READ, or a stage the
        # description no longer holds: said in its reader's words.
        state, detail = "unreadable", str(exc)
    return status_words(state, detail)


@dataclass(frozen=True)
class ScratchAnswer:
    """`jobset scratch`'s answer (`job-system.md` § 5.3): every file of an
    engine's scratch the calculation's runs hold (``found``), those a run
    still going keeps, each with why (``kept``), and those free to remove
    (``free``)."""
    found: list
    kept: list
    free: list


def scratch_answer(calc) -> ScratchAnswer:
    """WHICH OF A CALCULATION'S SCRATCH A RUN STILL GOING KEEPS -- asked of
    each RUN, never of its stage's newest: a run is going when a job
    launched from this machine that holds it is going, or this machine
    cannot tell (the jobs door, `joblist.is_going`), or when the run door
    reads it queued or running (`continuation.read_run`, the door `status`
    reads); a run whose state does not read keeps its scratch too, said.
    Reads names, states and the jobs' files, and removes nothing."""
    from ..joblist import Asked, going_of
    from .materialize import scratch_in
    base = Path(calc.base)
    found = scratch_in(calc)
    if not found:
        return ScratchAnswer([], [], [])
    asked = Asked()
    kept, free = [], []
    for f in found:
        why = None
        # A FILE IN NO RUN is no run's to keep.
        if f.run is not None:
            # A JOB THAT HOLDS THE RUN STILL GOING, or one this machine
            # cannot ask (`joblist.going_of`): its scratch kept.
            going, job, said = going_of(base, f.run, asked)
            if going is not False:
                why = f"job {job.id} -- {said}"
            if why is None:
                try:
                    # THE RUN'S STATE BY ITS KIND'S RULE -- a run of points
                    # by its points (`continuation.read_run`).
                    _c, state, _v, detail = read_run(calc, f.stage, f.run)
                except (OSError, ValueError, KeyError) as exc:
                    why = f"its state does not read: {exc}"
                else:
                    if state in LIVE_STATES:
                        why = state
                    elif state == "unreadable":
                        why = f"its state does not read: {detail}"
        (kept if why else free).append((f, why) if why else f)
    return ScratchAnswer(found, kept, free)


__all__ = ["StageStatus", "JobSetStatus", "jobset_status", "unreadable_status",
           "JobAnswer",
           "job_members",
           "run_folders", "every_run", "points_view", "ladder_view",
           "stage_view",
           "views_of", "stage_line", "plugins_said",
           "RunReading", "run_reading", "run_answer",
           "point_steps",
           "render_status", "render_stage_status", "next_step_said",
           "ScratchAnswer",
           "scratch_answer"]
