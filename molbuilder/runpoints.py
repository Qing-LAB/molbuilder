"""A RUN OF POINTS' INDEX AND RULES -- the one record of a run's points as
its job sees them, and the one rule each for whether a point ran, is done,
is still to run, what the run's state is and what a point's end says
(`execution/runs-of-points.md` § 2.3, § 4).

MODULE  runpoints (floor 1 + stdlib; travels beside the job in every
        bundle a member's `TRAVELS_WITH` brings it into -- the monitor's,
        a SIESTA vibration's, the PySCF script's: `runwrap.bundle_members`)
ROLE    the run's index -- one per run, at its root
        (``<label>_<NN>_<stage>.points.json``, :func:`index_path`) --
        written by launch (:func:`empty_index`, :func:`add_point`),
        stamped by each point's report steps (:func:`stamp_start`,
        :func:`stamp_end`, :func:`stamp_step_error`, :func:`stamp_finish`)
        and extended by a planner's after-step (:func:`add_point`).  Each
        point's entry says what it needs, what it must hold and whether its
        verdict counts, so the job judges every point with no molbuilder
        installed; the kind's pick stamps it (:func:`pick`,
        :func:`pick_empty`, :func:`pick_failed`), and what is to come is
        composed each time it is asked, never stored
        (:func:`rows_and_queue`).  This machine reads every
        point from its own files and asks the index only what the job
        decided about it (`runs-of-points.md` § 2.3).  The
        rules -- :func:`rows_of`, :func:`still_to_run`, :func:`close`,
        :func:`run_state`, :func:`said` -- and the words a kind's record
        names (:func:`part`) are one for every kind: no kind, phase or file
        of one is named here.
USED-BY `jobset.submit` (launch), `jobset.points`, `jobset.continuation`,
        `jobset.prep` (:func:`taken_from`), `runs` (a point's own folder
        read alone; a record naming a point taken over by the point that
        computed it, `Run.record_name`), `transport.reuse` (`origin`),
        `runwrap` (the relaunch words, a part's module),
        `kind_table` (the run's finished words), `monitor` (the report
        steps, a member's line, `notify`), `spectra.siesta_vibration` (the
        vibration's own steps), `siesta.vibration_phases` and
        `spectra.vibration_points` (the pair's declaration), the words a
        reader names a point by -- `spectra.raman`, `spectra.optical_data`,
        `transport.record` -- and `parse.sidecars.run_points`
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# TWO WAYS, because this module travels beside a job, where the package is
# not installed.
try:                                       # inside molbuilder
    from . import persist as _persist
    from . import runfiles as _rf
    from .calcdirs import RunPlace
    from .parse.engines._run_ending import (DONE, ENDED_WORDS, FAILED,
                                            LEFT_OUT, NOT_DONE, NOT_RUN,
                                            holds, not_done_why,
                                            points_state)
    from .paths import run_folder_of
    from .runrecord import TAKEN_OVER, LaunchRecordError
    #: Where this module was imported from: the package, or the bundle
    #: beside a job -- where a part the index names is resolved too
    #: (:func:`part`).
    _IN_PACKAGE = True
except ImportError:                        # beside a job
    import persist as _persist  # type: ignore[no-redef]
    import runfiles as _rf  # type: ignore[no-redef]
    from _run_ending import (DONE, ENDED_WORDS,  # type: ignore[no-redef]
                             FAILED, LEFT_OUT, NOT_DONE, NOT_RUN, holds,
                             not_done_why, points_state)
    from paths import run_folder_of  # type: ignore[no-redef]
    from runrecord import (TAKEN_OVER,  # type: ignore[no-redef]
                           LaunchRecordError)
    from calcdirs import RunPlace  # type: ignore[no-redef]
    _IN_PACKAGE = False

SCHEMA = "molbuilder/run-points@1"

#: WHEN THE RUN IS FINISHED (`runs-of-points.md` § 1.3; the kind table's
#: ``finished``): every point DONE (a point's own word, `_run_ending`), or
#: every point RAN -- converged or not.
RAN = "ran"

#: WHAT A RELAUNCH DOES with a point short of done (`runs-of-points.md`
#: § 1.2): runs it AGAIN from its start, or CONTINUES it from its own last
#: state.
AGAIN, CONTINUE = "again", "continue"

#: A POINT ITS ENDED WALK NEVER STARTED is :data:`NOT_RUN` -- spelled
#: beside the run of points' state rule (`_run_ending.points_state`) --
#: and its reason where no need up its chain failed: the walk stopped.
NEVER_REACHED = "the run ended before it reached this point"
#: ...and what its own folder says of it, read alone (`runs.concluded`):
#: the definition's words, true whichever the reason (`runs-of-points.md`
#: § 1.3) -- its run's rows say which (:func:`why_not_run`).
NOT_STARTED = "its run ended without starting it"

#: A POINT NOT YET *ENDED* (`runs-of-points.md` § 1.3) -- queued, pending or
#: running, its result still to come: the one word a reader that names such
#: a point beside the ended ones says it by (a transport record's pending
#: points, the Raman view's side with no result).
NOT_ENDED = "not ended"

# --------------------------------------------------------------------- #
#  The file -- where it lies, read, written                              #
# --------------------------------------------------------------------- #

def index_path(run_dir, names) -> Path:
    """Where the run's index lies: at the run's root,
    ``<label>_<NN>_<stage>.points.json`` (`runfiles.ROLE_POINTS`) -- launch
    writes it there, and every point reads it."""
    return Path(run_dir) / names.name(_rf.ROLE_POINTS)


def index_of(run_dir, names) -> Optional[Path]:
    """THE RUN'S INDEX, where it has one -- ``None`` for a run launch has
    not written one for (a run prep opened and nobody launched, a rung that
    runs once)."""
    path = index_path(run_dir, names)
    return path if path.is_file() else None


def index_in(run_dir) -> Optional[Path]:
    """THE RUN'S INDEX, for a caller that holds the run's folder and not its
    names -- found by its role (`runfiles.ROLE_POINTS`, read off a name
    alone); ``None`` for a folder holding none."""
    return next(iter(_rf.find_by_role(run_dir, _rf.ROLE_POINTS)), None)


#: EVERY KEY AN INDEX STATES after its schema and writer, in the order
#: :func:`empty_index` writes them -- the one list of them: the writer
#: writes these, and the reader checks a file against them, a key it does
#: not know, a later molbuilder's, said reading and refused acting
#: (`job-contracts.md` § 6.1b).
_INDEX_BODY = ("stage", "unit", "finished", "count", "outcome", "queue",
               "facts", "points", "finish", "pick_ended")
#: WHAT THE INDEX'S READER DECLARES OF IT (`job-contracts.md` § 6.1b): one
#: version, its writer stated where launch wrote it.
_FAMILY = _persist.Family.of(SCHEMA, written_by_key=_persist.WRITTEN_BY)


def read_index(path) -> Dict[str, Any]:
    """The index at ``path``, refused by name when it does not read or is
    not one of this schema, as every record of a run is
    (`runrecord.LaunchRecordError`, a ``ValueError``): said where the run
    is shown, never the whole status; a key it does not know said, and
    refused acting."""
    p = Path(path)
    try:
        return _persist.read_record(
            p, _FAMILY, known=("schema", _persist.WRITTEN_BY, *_INDEX_BODY),
            needed=())
    except _persist.ActingRefused:
        raise
    except (OSError, ValueError) as exc:
        # THE FILE NAMED ONCE (`persist.named_once`).
        raise LaunchRecordError(
            _persist.named_once(_persist.file_label(p), exc)) from exc


def write_index(path, index: Dict[str, Any], *, plan=None) -> Path:
    """The index written whole, atomically (`persist.write_json`) -- or,
    given ``plan`` (`jobset.planned.Plan`, launch's), into the plan
    instead of the disk, the same text (`persist.json_text`)."""
    return _persist.write_json(path, index, plan=plan)


def index_at(run_dir, names) -> Optional[Dict[str, Any]]:
    """THE RUN'S INDEX, READ (:func:`index_of`, :func:`read_index`) --
    ``None`` for a run launch has not written one for."""
    path = index_of(run_dir, names)
    return read_index(path) if path is not None else None


def taken_from(run_dir, rel: str) -> Optional[str]:
    """WHERE A POINT TAKEN OVER CAME FROM -- the point the point in ``rel``
    was taken over from, as launch decided it and wrote it into the run's
    index; ``None`` for a point the run walks itself, or a run with no
    index (`runs-of-points.md` § 5).  The index is found by :func:`index_in`; a
    reader holding a point's folder alone asks :func:`point_taken_from`."""
    found = index_in(run_dir)
    index = read_index(found) if found is not None else None
    if index is None:
        return None
    return (entry_of(index, rel) or {}).get("taken_from") or None


def point_taken_from(base, folder) -> Optional[str]:
    """WHERE THE POINT IN ``folder`` WAS TAKEN OVER FROM -- a point of a run
    of points of the calculation in ``base`` -- by :func:`taken_from`, its
    run's index found by role; ``None`` for a run's own folder, a point its
    run walked, a run with no index.  The door of a reader holding a
    folder alone: the Run panel's record, `reuse.origin`, the steps data
    file, a record naming the point (`runs.Run.record_name`), a
    force-constant call's runs (`spectra.siesta_vibration.call_parts`).  Where it lies
    is :func:`taken_from_folder`'s."""
    base, folder = Path(base).resolve(), Path(folder).resolve()
    rel = folder.relative_to(base)
    run = run_folder_of(rel)
    if run is None or run == rel:
        return None
    return taken_from(base / run, rel.relative_to(run).as_posix())


def taken_from_folder(base, taken: str) -> Optional[Path]:
    """WHERE A ``taken_from`` LIES -- the one reading of the record
    (`execution/runs-of-points.md` § 2.3): the folder of a point of this
    calculation, in ``base``, where it lies there; ``None`` where it names a
    point of a finished calculation a reuse takes from, its folder from the
    projects tree, which the record holds as it is.  Asked by every reader
    that follows a point taken over: `transport.reuse.origin`,
    `runs.Run.record_name`, `spectra.siesta_vibration.call_parts` (a
    force-constant call's runs)."""
    here = Path(base) / taken
    return here if here.exists() else None


# --------------------------------------------------------------------- #
#  Written by launch, extended by a planner                              #
# --------------------------------------------------------------------- #

def empty_index(*, stage: str, record, facts=None) -> Dict[str, Any]:
    """An index with no point yet -- what launch starts from: the stage, the
    kind table's record of the pair's run of points (``record``, a
    `kind_table.RunOfPoints`: what one point is called, when the run is
    finished, its words and, where its kind picks, its composer of what is
    to come -- ``None`` for one that does not), copied since the job has no
    kind table, and the kind's facts about the run (`PointsOf.run_facts`)."""
    body = {"stage": stage, "unit": record.unit,
            "finished": record.finished, "count": record.count,
            "outcome": record.outcome, "queue": record.queue,
            "facts": dict(facts or {}),
            "points": [], "finish": None, "pick_ended": None}
    return {"schema": SCHEMA, **_persist.written_by(),
            **{key: body[key] for key in _INDEX_BODY}}


#: WHAT A POINT TAKEN OVER KEEPS of the entry of the run that computed it
#: (`runs-of-points.md` § 2.3): what that run knew of it -- its facts, its
#: outcome and its verdict -- and none of its stamps.
CARRIED = ("facts", "outcome", "verdict")


def add_point(index: Dict[str, Any], *, rel: str, words: str, phase: str,
              round: str, needs: Sequence[str] = (),
              must_hold: Sequence[Tuple[Any, str]] = (),
              verdict_counts: bool = True,
              planned_by: Optional[str] = None,
              taken_from: Optional[str] = None,
              facts: Optional[Dict[str, Any]] = None,
              outcome: Optional[str] = None,
              verdict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A point of the run, as launch or its planner knows it
    (`runs-of-points.md` § 2.3), appended in the LISTING ORDER: its folder
    below the run, its words, its phase and round, the points it needs --
    each already listed, so the listing order is the order points build on
    one another in -- what it must hold (``[(product, words)]``), whether
    its verdict counts, the point that planned it, the run it was taken
    over from, the kind's facts and, a point taken over, its outcome and
    its verdict (:data:`CARRIED`).  A folder listed twice is refused."""
    have = {e["rel"] for e in index.setdefault("points", [])}
    if rel in have:
        raise ValueError(f"the run's index lists {rel!r} already")
    odd = [n for n in needs if n not in have]
    if odd:
        raise ValueError(f"{rel!r} needs {', '.join(odd)}, which the run's "
                         f"index does not list before it")
    row = {"rel": rel, "words": words, "phase": phase, "round": round,
           "needs": list(needs),
           "must_hold": [[p, w] for p, w in must_hold],
           "verdict_counts": bool(verdict_counts),
           "planned_by": planned_by, "taken_from": taken_from,
           "started": None, "ended": None, "exit": None, "verdict": verdict,
           "step_error": None, "not_run": None, "outcome": outcome,
           "picked": None, "left_out": None,
           "facts": dict(facts or {})}
    index["points"].append(row)
    return row


def entry_of(index: Dict[str, Any], rel: str) -> Optional[Dict[str, Any]]:
    """The index's entry for the point in ``rel``, or ``None``."""
    return next((e for e in index.get("points") or []
                 if e.get("rel") == rel), None)


def planned_by(index: Dict[str, Any], rels) -> List[Dict[str, Any]]:
    """Every entry a point in ``rels`` planned, in the listing order -- the
    points a launch again takes with their planner (`runs-of-points.md`
    § 3, op. 2)."""
    rels = set(rels)
    return [e for e in index.get("points") or []
            if e.get("planned_by") in rels]


def taken_over_unplanned(index: Dict[str, Any], rels) -> bool:
    """Whether the planners ``rels`` were each taken over (their entry's
    ``taken_from``) and list no point they planned -- a run whose planning
    never ran, or failed (`runs-of-points.md` § 1.2, *A planner carried
    plans again*): its launch again plans again, and what it will run is
    its kind's ``to_come`` (§ 2.2) meanwhile."""
    rels = list(rels)
    return (bool(rels)
            and all((entry_of(index, rel) or {}).get("taken_from")
                    for rel in rels)
            and not planned_by(index, rels))


def _entry(index: Dict[str, Any], rel: str) -> Dict[str, Any]:
    got = entry_of(index, rel)
    if got is None:
        raise ValueError(f"the run's index lists no point {rel!r}")
    return got


# --------------------------------------------------------------------- #
#  Stamped by the report steps (and a kind's own steps)                  #
# --------------------------------------------------------------------- #

def stamp_start(index: Dict[str, Any], rel: str, at: str) -> Dict[str, Any]:
    """The point's start -- its one start in the run."""
    row = _entry(index, rel)
    row["started"] = at
    return row


def stamp_end(index: Dict[str, Any], rel: str, at: str, exit_code: int,
              verdict) -> Dict[str, Any]:
    """The point's end, its engine's exit and its verdict -- what its output
    says it converged (``(of, converged)``, `_run_ending.verdict_of`),
    ``None`` where it says nothing."""
    row = _entry(index, rel)
    row.update(ended=at, exit=int(exit_code),
               verdict=({"of": verdict[0], "converged": bool(verdict[1])}
                        if verdict else None))
    return row


def stamp_step_error(index: Dict[str, Any], rel: str, what: str,
                     error: Optional[str] = None) -> Dict[str, Any]:
    """What the point's own step could not do -- kept where the step said
    it first, its own words over a report step's."""
    row = _entry(index, rel)
    if row.get("step_error") is None:
        row["step_error"] = {"what": what, "error": error}
    return row


def stamp_finish(index: Dict[str, Any], ended: str) -> Dict[str, Any]:
    """When the run's end ran (`runs-of-points.md` § 2.3)."""
    index["finish"] = {"ended": ended}
    return index


def note(index: Dict[str, Any], rel: str, *, outcome: Optional[str] = None,
         **facts) -> Dict[str, Any]:
    """What a kind's own step writes of its point: its facts, and what it
    came to in its kind's words (``outcome``)."""
    row = _entry(index, rel)
    row.setdefault("facts", {}).update(facts)
    if outcome is not None:
        row["outcome"] = outcome
    return row


# --------------------------------------------------------------------- #
#  The kind's pick (`runs-of-points.md` § 1.2, *The kind's pick*)        #
# --------------------------------------------------------------------- #

#: HOW THE LAST PICK ENDED -- the index's top-level ``pick_ended``
#: (§ 1.2 rules 5, 8; § 2.3): ``{"how": PICK_EMPTY, "why": the kind's
#: reason for what it leaves out}`` once a pick found nothing, ``{"how":
#: PICK_FAILED, "why": …}`` once one failed; ``None`` while the last found
#: a point.  What the run's end reads (:func:`close`), naming no kind.
PICK_EMPTY, PICK_FAILED = "empty", "failed"


@dataclass(frozen=True)
class Queue:
    """WHAT IS TO COME in a picking container (§ 1.2, rule 4) -- the
    answer of the kind's composer, the kind table's record's ``queue`` part,
    on the job (:func:`rows_and_queue`) and on this machine
    (`continuation.points_state`) alike, never stored: ``turns``, the
    folders of the points the pick would run, in the order it would run
    them, the first the one it names now; ``why_left_out``, the kind's
    reason for a point it would not run, said where the run ends on an
    empty pick (rule 5); ``none_left``, the kind's words of why nothing is
    left to pick -- a launch again refused on a finished run says them
    (rule 10); ``beside``, what the kind says beside each point's turn, by
    folder (a vibration: its mode's weight and where that comes from),
    which the rows carry."""
    turns: Tuple[str, ...]
    why_left_out: str
    none_left: str = ""
    beside: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def turn_of(self) -> Dict[str, int]:
        """Each point's turn, by its folder -- 0 the one picked now."""
        return {rel: k for k, rel in enumerate(self.turns)}


#: THE WORDS OF WHAT IS TO COME OF A POINT, the key of :attr:`Queue.beside`
#: a reader prints beside a point's state (`jobset status <stage>`): the
#: kind's own words for its turn -- a vibration's weight and place.
COMING = "coming"


def with_queue(rows, queue: Queue) -> List[Dict[str, Any]]:
    """``rows`` with what is to come (§ 1.2, *The kind's pick*, rule 4):
    each its ``turn`` in ``queue`` -- ``None`` for one it would not run --
    and what the kind says beside it.  The one way the turns reach rows:
    the job's (:func:`rows_and_queue`), this machine's
    (`continuation.points_state`) and a stage's not launched yet, or
    launched taking its planners over and not planned yet
    (`points.PointsOf.to_come`)."""
    turns = queue.turn_of()
    return [dict(r, turn=turns.get(r["rel"]),
                 **(queue.beside.get(r["rel"]) or {})) for r in rows]


def rows_and_queue(index: Dict[str, Any], run_dir
                   ) -> Tuple[List[Dict[str, Any]], Optional[Queue]]:
    """A RUN'S ROWS WITH WHAT IS TO COME, ON THE JOB (§ 1.2, *The kind's
    pick*, rule 4) -- ``(rows, queue)``: the rows :func:`rows_of` judges,
    with the turns and the kind's words laid on them (:func:`with_queue`)
    by the ``queue`` part the index names (§ 2.3), resolved here
    (:func:`part`) and asked now, over those rows, the index's facts and
    the stage's folder -- so a file the person changes while the run goes,
    a vibration's ``raman-order``, counts the next time it is asked -- and
    that queue; for a kind that does not pick, its rows as they are and
    ``None``.  The one door every reader of a turn on the job asks: the
    pick, the monitor's count -- a member's line and every event's -- the
    pace and the time-limit warning (`run-reports.md` § 2.8)."""
    rows = rows_of(index, run_dir)
    ref = index.get("queue")
    if not ref:
        return rows, None
    queue = part(ref)(rows, index.get("facts") or {},
                      RunPlace.of(run_dir).stage_dir)
    return with_queue(rows, queue), queue


def pick(index: Dict[str, Any], queue: Queue, at: str) -> Optional[str]:
    """THE PICK, STAMPED (§ 1.2 rules 3, 5): the first of ``queue``'s
    turns -- what is to come, composed as it is asked
    (:func:`rows_and_queue`), never written into the index -- stamped
    ``picked`` at ``at`` and returned, its folder; an empty queue recorded
    as how the pick ended (``pick_ended``: :data:`PICK_EMPTY`, with the
    kind's reason) and ``None`` returned.  A point is picked at most once
    a run: naming one picked, ended or taken over is refused."""
    if not queue.turns:
        pick_empty(index, queue.why_left_out)
        return None
    first = _entry(index, queue.turns[0])
    if (first.get("picked") is not None or first.get("ended") is not None
            or first.get("taken_from") is not None):
        raise ValueError(f"the pick names {first['rel']!r}, which this run "
                         f"has picked, ended or taken over already")
    first["picked"] = at
    index["pick_ended"] = None
    return first["rel"]


def write_next_point(container_dir, rel: Optional[str]) -> Path:
    """THE PICK'S NAME, into its container's ``next-point``
    (`runfiles.NEXT_POINT_FILE`; § 1.2, rule 3): the folder name of the
    point at ``rel`` below the run, or nothing, which ends the loop --
    replaced whole by the one writer (`persist.write_bytes`), so the walk
    never reads half a name."""
    name = Path(rel).name if rel else ""
    return _persist.write_bytes(Path(container_dir) / _rf.NEXT_POINT_FILE,
                                (f"{name}\n" if name else "").encode("utf-8"))


def pick_empty(index: Dict[str, Any], why: str) -> Dict[str, Any]:
    """A PICK THAT FOUND NOTHING, recorded (§ 1.2, rule 5): ``pick_ended``
    :data:`PICK_EMPTY` with the kind's reason for what it leaves out --
    written by the pick, and by a launch whose own pick found nothing
    (rule 10); the run's end then stamps each planned point never picked
    *left out* (:func:`close`)."""
    index["pick_ended"] = {"how": PICK_EMPTY, "why": str(why)}
    return index


def pick_failed(index: Dict[str, Any], why: str) -> Dict[str, Any]:
    """A PICK THAT FAILED, recorded (§ 1.2, rule 8): ``pick_ended``
    :data:`PICK_FAILED` and ``why`` -- the run's end then says each point
    not ended *not run*, its reason *the pick failed: …* (:func:`close`)."""
    index["pick_ended"] = {"how": PICK_FAILED, "why": str(why)}
    return index


# --------------------------------------------------------------------- #
#  The rules (`runs-of-points.md` § 4)                                   #
# --------------------------------------------------------------------- #

def step_error_words(err) -> Optional[str]:
    """What a point's own step could not do (its index entry's
    ``step_error``), in words; ``None`` where it did all it had to -- the
    one reading, :func:`rows_of`'s and the status door's
    (`continuation.point_rows`)."""
    if not err:
        return None
    return (f"{err['what']}: {err['error']}" if err.get("error")
            else str(err["what"]))


def taken_over_failed(entry: Mapping[str, Any]) -> Optional[str]:
    """WHY A POINT TAKEN OVER FAILED HERE (`runs-of-points.md` § 4.1): a
    point taken over ran where it was computed, unless its kind's step, run
    on it again in this run, failed -- a planner planning again, `point
    planned` (§ 1.2) -- that step's words; ``None`` for a point not taken
    over, or one whose step did not fail.  The one rule the job's rows
    (:func:`rows_of`) and this machine's (`continuation.point_rows`) read."""
    if entry.get("taken_from") is None:
        return None
    return step_error_words(entry.get("step_error"))


def rows_of(index: Dict[str, Any], run_dir) -> List[Dict[str, Any]]:
    """EACH POINT THE INDEX LISTS, JUDGED (`runs-of-points.md` § 4.1, § 4.2)
    -- in the listing order, each row the point's facts and its judgement,
    one shape on both sides: ``ran`` -- taken over, or its engine exited 0,
    with no failure of its own step either way; ``done`` -- it ran, and the one rule
    (`_run_ending.not_done_why`) says nothing against its verdict where it
    counts and the files it must hold; ``ended`` -- it ran, failed, was
    taken over, the walk never ran it, or its kind's pick left it out;
    ``state`` its run's, as the status door says it -- ``finished`` (it
    ran), ``failed`` (it ran and ended with an error), ``not run`` (the
    ended walk never started it, :data:`NOT_RUN`), ``left out`` (the run
    ended on a pick that never chose it, :data:`LEFT_OUT`: never done,
    never short of done), ``running`` (started), ``queued``; ``why`` it is
    short of done; ``picked`` and ``left_out`` as the job stamped them
    (`runs-of-points.md` § 1.2, *The kind's pick*) -- what is to come laid
    on them by :func:`rows_and_queue`, never read from the index."""
    place = RunPlace.of(run_dir)
    rows = []
    for e in index.get("points") or []:
        taken = e.get("taken_from") is not None
        never = e.get("not_run")
        left = e.get("left_out")
        stamped = e.get("ended") is not None
        ended = taken or never is not None or left is not None or stamped
        missing = [w for p, w in e.get("must_hold") or []
                   if not holds(place.point(e["rel"]), p)]
        if never is not None:
            ran, why = False, never
        elif left is not None:
            ran, why = False, None
        elif taken:
            failed = taken_over_failed(e)
            ran = not failed
            why = failed or not_done_why(None, counts=False, missing=missing)
        elif stamped:
            failed = "; ".join(w for w in (
                f"exit {e.get('exit')}" if int(e.get("exit") or 0) != 0
                else None, step_error_words(e.get("step_error"))) if w)
            ran = not failed
            said = e.get("verdict")
            why = failed or not_done_why(
                (said["of"], bool(said["converged"])) if said else None,
                counts=bool(e["verdict_counts"]), missing=missing)
        else:
            ran, why = False, None
        rows.append({**(e.get("facts") or {}),
                     "rel": e["rel"], "words": e["words"],
                     "phase": e.get("phase"), "round": e.get("round"),
                     "needs": list(e.get("needs") or ()),
                     "planned_by": e.get("planned_by"),
                     "taken_from": e.get("taken_from"),
                     "outcome": e.get("outcome"),
                     "started": e.get("started"), "ended_at": e.get("ended"),
                     "exit": e.get("exit"), "step_error": e.get("step_error"),
                     "ended": ended, "ran": ran,
                     "done": ended and why is None and left is None,
                     # ITS RUN'S STATE IN THE STATUS DOOR'S WORDS: a
                     # launched point not ended runs once its start is
                     # stamped, else waits in the walk.
                     "state": (("running" if e.get("started") else "queued")
                               if not ended else
                               NOT_RUN if never is not None else
                               LEFT_OUT if left is not None else
                               "finished" if ran else "failed"),
                     "why": why, "not_run": never,
                     "picked": e.get("picked"), "left_out": left})
    return rows


def walk_began(index: Dict[str, Any]) -> bool:
    """Whether the run's walk has started a point it walks itself -- one
    whose start the index stamps (:func:`stamp_start`), never one taken
    over from an earlier run (`runs-of-points.md` § 4.5): what tells a
    walk that ended before any point from one that ended among them."""
    return any(e.get("started") is not None and e.get("taken_from") is None
               for e in index.get("points") or [])


def _clear(rows) -> Dict[str, bool]:
    """For each point, whether nothing up its needs' chain stops it: a need
    that has ended RAN; one that has not, its own needs clear -- asked in
    the listing order, where every need comes before what needs it."""
    clear: Dict[str, bool] = {}
    for r in rows:
        clear[r["rel"]] = (r["ran"] if r["ended"]
                           else all(clear.get(n, True) for n in r["needs"]))
    return clear


def still_to_run(rows) -> List[Dict[str, Any]]:
    """THE POINTS THE WALK MAY STILL RUN (`runs-of-points.md` § 4.3): not
    ended, and every need up its chain that has ended ran -- a device
    voltage that fails ends the chain that starts from it, a relaxation
    that fails leaves the force constants unrun."""
    rows = list(rows)
    clear = _clear(rows)
    return [r for r in rows if not r["ended"]
            and all(clear.get(n, True) for n in r["needs"])]


def left_to_run(rows) -> List[Dict[str, Any]]:
    """THE POINTS THE WALK WILL STILL RUN, as the pace and the time-limit
    warning count them (`runs-of-points.md` § 4.7): still to run
    (:func:`still_to_run`) -- in a run whose kind picks (a point of it
    picked), a planned point only where its pick named it or it has a
    turn: the one underway and those to come (§ 1.2, *The kind's pick*,
    rule 4), ``rows`` as :func:`rows_and_queue` gives them."""
    rows = list(rows)
    picking = any(r.get("picked") is not None for r in rows)
    return [r for r in still_to_run(rows)
            if not picking or not r.get("planned_by")
            or r.get("picked") is not None or r.get("turn") is not None]


def why_not_run(rows, rel: str) -> str:
    """WHY THE WALK DOES NOT RUN the point in ``rel`` (`runs-of-points.md`
    § 4.5): *it builds on <words>, which failed* -- the first need up its
    chain that failed -- or :data:`NEVER_REACHED`."""
    by_rel = {r["rel"]: r for r in rows}
    queue, seen = list(by_rel[rel]["needs"]), set()
    while queue:
        need = by_rel.get(queue.pop(0))
        if need is None or need["rel"] in seen:
            continue
        seen.add(need["rel"])
        if need["ended"]:
            if not need["ran"]:
                return f"it builds on {need['words']}, which failed"
        else:
            queue.extend(need["needs"])
    return NEVER_REACHED


def close(index: Dict[str, Any], rows) -> Dict[str, Any]:
    """THE WALK OVER -- no point left to run: each point it never ran
    stamped so, by how the last pick ended (``pick_ended``,
    `runs-of-points.md` § 1.2, rules 5 and 8): after an empty pick, a
    planned point never picked *left out*, the kind's reason its
    ``left_out`` (:data:`LEFT_OUT`); after a pick that failed, *not run*,
    *the pick failed: …*; every other, *not run*, ``not_run`` its why
    (:func:`why_not_run`) -- as the status door says a point the ended
    walk never reached."""
    rows = list(rows)
    ended = index.get("pick_ended") or {}
    for r in rows:
        if r["ended"]:
            continue
        e = _entry(index, r["rel"])
        if (ended.get("how") == PICK_EMPTY and e.get("planned_by")
                and e.get("picked") is None):
            e["left_out"] = ended.get("why") or LEFT_OUT
        elif ended.get("how") == PICK_FAILED:
            e["not_run"] = f"the pick failed: {ended.get('why')}"
        else:
            e["not_run"] = why_not_run(rows, r["rel"])
    return index


def state_word(row: Dict[str, Any]) -> str:
    """A POINT'S OWN WORD (`runs-of-points.md` § 1.3) -- the one every
    printer of a point says it by: one of :data:`ENDED_WORDS` -- *done*;
    *failed*, it ran and ended with an error; *not run*, its ended walk
    never started it (§ 4.5); *left out*, its kind's pick never chose it
    (§ 1.2); *not done*, it ran to its end and is not done -- else its
    run's state as it stands (*queued*, *running*).  ``row`` the job's
    (:func:`rows_of`) or `status`'s (`continuation.point_rows`)."""
    if row.get("done"):
        return DONE
    state = row.get("state")
    return (NOT_RUN if state == NOT_RUN else
            LEFT_OUT if state == LEFT_OUT else
            FAILED if state == "failed" else
            NOT_DONE if state == "finished" else str(state))


def not_done_words(row: Dict[str, Any]) -> str:
    """A point short of done, in the words a failed part and a failed finish
    name it by (`run-reports.md` § 2.9): its words, its own word
    (:func:`state_word`) and why."""
    return f"{row['words']}: {state_word(row)} -- {row['why'] or row['state']}"


def tally(rows) -> Tuple[int, int, int, int]:
    """How many of ``rows`` are done and taken over (its run index's
    ``taken_from``, :data:`TAKEN_OVER`), failed, are not run, and ran to
    their end and are not done -- not converged where that counts, or a
    file it must leave missing (`runs-of-points.md` § 1.3, § 1.4): what a
    kind's count says beside its points done (§ 4.7), one rule for the
    job's rows and `status`'s, each row's ``state`` its run's."""
    rows = list(rows)
    return (sum(1 for r in rows if r["done"] and r.get("taken_from")),
            sum(1 for r in rows if r.get("state") == "failed"),
            sum(1 for r in rows if r.get("state") == NOT_RUN),
            sum(1 for r in rows
                if r.get("state") == "finished" and not r["done"]))


def run_state(rows, index: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """THE RUN'S STATE, once no point is left to run (`runs-of-points.md`
    § 4.4) -- one rule, the job's and `status`'s: by the index's
    ``finished`` -- every point done, or every point ran
    (`_run_ending.points_state`), a point :data:`LEFT_OUT` counting as
    either (§ 1.2, rule 7) -- ``finished``, else ``failed``, whatever
    became of its result.  Its words: where not every point is done, the
    first short of done in the listing order, and how many when more than
    one is -- *short of done*, or *not done* where every one of them ran to
    its end (`runs-of-points.md` § 1.3) -- ``None`` when nothing is wrong."""
    rows = list(rows)
    counted = [r for r in rows if r["state"] != LEFT_OUT]
    if index["finished"] == DONE:
        state = "finished" if all(r["done"] for r in counted) else "failed"
    else:
        state = points_state(r["state"] for r in rows)
    rows = counted
    left = [r for r in rows if not r["done"]]
    short = (NOT_DONE if all(r["state"] == "finished" for r in left)
             else "short of done")
    why = (not_done_words(left[0]) + (
        f"; {len(left)} of {len(rows)} {index['unit']}s {short}"
        if len(left) > 1 else "")) if left else None
    return state, why


def reason(row: Dict[str, Any]) -> str:
    """A FAILED PART'S REASON, the key it is said once by (`run-reports.md`
    § 2.9): its exit where not 0, else what its own step could not do, else
    the rule's words, else its state."""
    if row.get("exit") is not None and int(row["exit"]) != 0:
        return f"exit {row['exit']}"
    err = row.get("step_error")
    if err:
        return str(err["what"])
    return row.get("why") or row.get("state") or NOT_DONE


def round_ended(rows, rel: str) -> bool:
    """Whether the round of the point in ``rel`` has no point left to run --
    its last to end has ended (`runs-of-points.md` § 4.6)."""
    rows = list(rows)
    mine = next(r for r in rows if r["rel"] == rel)
    return not any(r["round"] == mine["round"] for r in still_to_run(rows))


def round_outcome(index: Dict[str, Any], rows, rel: str, run_dir, names
                  ) -> Optional[str]:
    """THE OUTCOME OF THE ROUND of the point in ``rel``, by the record's
    ``outcome`` part (`runs-of-points.md` § 2.1) -- ``None`` where it says
    none.  Its failure is the caller's to log: words that cannot be
    composed never keep the run from speaking."""
    rows = list(rows)
    mine = next(r for r in rows if r["rel"] == rel)
    return part(index["outcome"])(index, rows, mine["round"], Path(run_dir),
                                  names)


def said(rows, rel: str, outcome: Optional[str] = None
         ) -> Optional[Tuple[str, Optional[str], Optional[str]]]:
    """WHAT THE END OF THE POINT IN ``rel`` SAYS (`runs-of-points.md`
    § 4.6) -- ``(event, detail, reason)``, or ``None`` for nothing:
    ``finish`` when no point is left to run (its detail ``outcome``, the
    outcome of this point's round; the caller closes the index and puts the
    run's state before it); ``milestone`` when
    its round has no point left to run (``outcome``, else *<words>:
    done*); ``part_failed`` when it is short of done (once per
    ``reason``)."""
    rows = list(rows)
    mine = next(r for r in rows if r["rel"] == rel)
    if not still_to_run(rows):
        return "finish", outcome, None
    if round_ended(rows, rel):
        return "milestone", outcome or (f"{mine['words']}: done"
                                        if mine["done"]
                                        else not_done_words(mine)), None
    if not mine["done"]:
        return "part_failed", not_done_words(mine), reason(mine)
    return None


def outcomes(index: Dict[str, Any], rows, round_: str, run_dir, names
             ) -> Optional[str]:
    """A ROUND'S OUTCOME AS ITS POINTS SAID THEIRS -- each one's
    ``outcome``, written by its own after-step, joined -- ``None`` where
    none said one.  The record's ``outcome`` part of a kind whose points
    say their own (`runs-of-points.md` § 2.1)."""
    said_ = [r["outcome"] for r in rows
             if r["round"] == round_ and r.get("outcome")]
    return "; ".join(said_) or None


def count(index: Dict[str, Any], rows) -> str:
    """The run's count in its kind's words -- the record's ``count`` part
    over ``rows`` and the index's facts (`runs-of-points.md` § 4.7)."""
    return part(index["count"])(rows, index.get("facts") or {})


# --------------------------------------------------------------------- #
#  A part, resolved on either side                                       #
# --------------------------------------------------------------------- #

def _parts_of(ref: str) -> Tuple[str, str]:
    """``(module, NAME)`` of a record's ``module:NAME`` -- the one reading
    of the form; one without its ``:`` is refused naming it."""
    module, sep, name = str(ref).partition(":")
    if not sep:
        raise ValueError(f"{ref!r} is no part: \"module:NAME\"")
    return module, name


def module_of(ref: str) -> str:
    """The module a record's ``module:NAME`` names -- what travels beside a
    job for it (`runwrap`'s bundle)."""
    return _parts_of(ref)[0]


def part(ref: str) -> Any:
    """THE OBJECT A RECORD NAMES -- ``module:NAME`` -- from where this
    module itself came (`runs-of-points.md` § 2.1): the package on this
    machine; beside a job, the module the bundle holds under its last name
    -- never a molbuilder the job's environment may hold, which need not be
    the bundle's.  A name that does not resolve is refused naming it."""
    module, name = _parts_of(ref)
    try:
        mod = importlib.import_module(
            module if _IN_PACKAGE else module.rsplit(".", 1)[-1])
    except ImportError as exc:
        raise ValueError(f"{ref!r} does not resolve: {exc}") from exc
    try:
        return getattr(mod, name)
    except AttributeError as exc:
        raise ValueError(f"{ref!r} does not resolve: {exc}") from exc


__all__ = ["SCHEMA", "DONE", "RAN", "FAILED", "NOT_DONE", "ENDED_WORDS",
           "AGAIN", "CONTINUE", "NOT_RUN", "LEFT_OUT", "tally",
           "PICK_EMPTY", "PICK_FAILED", "Queue", "COMING", "with_queue",
           "rows_and_queue", "pick", "pick_empty", "pick_failed",
           "write_next_point",
           "NEVER_REACHED", "NOT_STARTED", "NOT_ENDED", "TAKEN_OVER", "walk_began",
           "index_path", "taken_from_folder",
           "index_of", "index_in", "read_index", "index_at", "write_index",
           "taken_from", "point_taken_from",
           "empty_index", "add_point", "entry_of", "planned_by",
           "taken_over_unplanned", "why_not_run",
           "taken_over_failed",
           "stamp_start", "stamp_end", "stamp_step_error", "stamp_finish",
           "step_error_words",
           "note", "rows_of", "still_to_run", "left_to_run", "close",
           "state_word",
           "not_done_words",
           "run_state", "reason", "round_ended", "round_outcome", "said",
           "outcomes", "count", "part", "module_of"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.parse.engines._run_ending",
                "molbuilder.calcdirs",
                "molbuilder.persist",
                "molbuilder.paths",
                "molbuilder.runfiles",
                "molbuilder.runrecord")
