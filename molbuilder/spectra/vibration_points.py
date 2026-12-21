"""A SIESTA VIBRATION'S RUN OF POINTS, DECLARED -- its points are its
SIESTA calls (`engines/vibration.md` § 5.11), and this is the declaration
the kind table's record names for the pair (``declaration``,
`execution/runs-of-points.md` § 2.2).

MODULE  spectra.vibration_points (floor 4, the declaration
        `jobset.points` reads): the phases, the calls and a call's entry are
        `siesta.vibration_phases`'s, which travels beside the job and holds
        no part of a higher floor; what a reader of the run's points asks is
        answered here, from the phases table (`PHASES`) and the stage's job
        (`Job.carried`, what it takes over) -- one phase named: the force
        constants, whose deck's `vibration` block a stage taking them over
        reads its own (:func:`_run_facts`).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from ..calcdirs import RunPlace
from ..runfiles import (COORDINATES_FILE, ROLE_SPECTRA,
                        compose)
from ..runpoints import index_at
from ..siesta.vibration_phases import (FC, OPTICAL, Call, calls_of,
                                       must_hold, phase, point_entry,
                                       queue_of)
from ..jobset.points import Container, PointsOf, Start


def _job_phases(calc, stage: str) -> Tuple[str, ...]:
    """The phases the stage's job was prepared with, as its row in the
    calculation's plan records them (`model.Job.phases`, written by prep)
    -- the plan as ``calc`` holds it: a prep's, with its rows merged in,
    else the one on disk; ``()`` for a stage prepared without phases, or
    none prepared."""
    job = calc.job(stage)
    return tuple(getattr(job, "phases", ()) or ())


def _prepared(phases) -> Tuple[Call, ...]:
    """The calls prep prepares, one per phase whose calls it does not leave
    to a planner -- in the phases' order."""
    return tuple(Call(p, p) for p in phases if not phase(p).planned)


def _declared_rung_points(calc, stage: str, *, read=None
                          ) -> Tuple[Call, ...]:
    """The calls known before the job -- one each for the phases the stage
    runs whose calls prep prepares (the relaxation, the force constants);
    a planned phase's calls exist only once their planner has run."""
    return _prepared(_job_phases(calc, stage))


def _declared_points_in(calc, stage: str, run) -> List[Tuple[Path, Call]]:
    """A run's calls -- those its index lists, each with its folder below
    the run; before launch wrote the index, the calls prep opened (the
    plan's row's phases as ``calc`` holds the plan, :func:`_job_phases`).
    The index is the run's one, written by the launch that opened the run."""
    place = RunPlace.of(run)
    index = index_at(place.run_dir, calc.home(stage).names)
    if index is None:
        return [(place.point(c.rel), c)
                for c in _prepared(_job_phases(calc, stage))]
    return [(place.point(c.rel), c) for c in calls_of(index)]


def _entry(calc, stage: str, point: Call, deck) -> dict:
    """The call's entry in the run's index -- the one shape the force
    constants' step writes too (`vibration_phases.point_entry`)."""
    e = point_entry(point, calc.task.label)
    return {k: e[k] for k in ("words", "phase", "round", "facts")}


def _must_hold(calc, stage: str, point: Call, folder, deck=None):
    return must_hold(point, calc.task.label)


def _start_of(calc, stage: str, point: Call, points) -> Start:
    """A CALL'S START AND NEEDS, its phase's row (`PHASES`; § 5.11, part 3):
    the seed -- the file of the phase it starts from -- from that phase's
    call where the run holds one, and the calls of the phases it needs."""
    rule = phase(point.phase)
    first = {}
    for q in points:
        first.setdefault(q.phase, q)
    source = first.get(rule.seed[0]) if rule.seed is not None else None
    return Start(source=source,
                 files=((compose(calc.task.label, rule.seed[1]),)
                        if source is not None else ()),
                 needs=tuple(first[n] for n in rule.needs if n in first))


def _containers(calc, stage: str) -> Tuple[Container, ...]:
    """The folders a run holds for its planned calls, opened with the run
    (§ 5.11, part 2): each planned phase the stage's job runs -- its folder,
    the call whose step plans its calls, the coordinates its planning
    writes into each, which a launch again copies into one it runs
    again; the pick walks its calls (§ 5.12, part 0)."""
    return tuple(Container(point=Call(p), planner=Call(rule.planned_by,
                                                       rule.planned_by),
                           inputs=(COORDINATES_FILE,))
                 for p in _job_phases(calc, stage)
                 if (rule := phase(p)).planned)


def _run_facts(calc, stage: str, *, carried, deck) -> dict:
    """The run's facts, for its index: the phases it walks (its job's row,
    `Job.phases`) -- what the count's words read -- and, where a launch
    again took the force constants over, the selection they applied, which
    the optical calls taken with them are its (§ 5.11, part 7).  AND A STAGE
    THAT TAKES THE FORCE CONSTANTS OVER (`Job.carried`; § 5.12) its own
    force-constant deck's `vibration` block, read off its prepared deck by
    the block's one reader (`deck_record.extract_vibration_record`): what
    its record step plans its optical calls by and its finish writes the
    result by -- its own *Raman for*, *Raman step*, stage and temperature --
    never the block of the deck the call was computed with, which the
    folder taken over keeps as it ran.  ``deck`` is a prepared point's deck,
    its name the stage's."""
    facts = {"phases": list(_job_phases(calc, stage))}
    if carried and carried.get("selection") is not None:
        facts["selection"] = carried["selection"]
    job = calc.job(stage)
    if job is not None and FC in (job.carried or ()):
        from ..calcdirs import prepared_folder
        from ..deck_record import extract_vibration_record
        from ..parse.fdf import read_deck
        own = (prepared_folder(calc.home(stage).dir, Call(FC, FC).prepared)
               / Path(deck).name)
        facts["vibration"] = extract_vibration_record(read_deck(own))
    return facts


def _to_come(calc, stage: str) -> list:
    """WHAT A *REFINE RAMAN* STAGE NOT LAUNCHED YET, OR LAUNCHED TAKING
    THE FORCE CONSTANTS OVER AND NOT PLANNED YET, WILL RUN (§ 5.12, part
    0, the queue row): its optical
    calls as its run will plan them --
    the equilibrium and both calls of every mode of the newest result of
    the stage it takes the force constants over from -- each with its turn
    and its mode's weight, by the stage's `raman-order` as it is now and
    its own *Raman for*, read off its prepared force-constant deck
    (:func:`_run_facts`).  ``[]`` for a stage that takes no force constants
    over -- its modes are its own, to come -- and where its source holds
    no result yet."""
    from ..jobset.continuation import source_stage
    from ..jobset.materialize import newest_on_label
    from ..runpoints import with_queue
    from ..sidecars.spectra import parse_spectra_json
    from ..siesta.vibration_phases import optical_calls
    if not _carried(calc, stage, Call(FC, FC)):
        return []
    src = source_stage(calc, stage)
    _run, result = (newest_on_label(calc.home(src).dir, ROLE_SPECTRA)
                    if src is not None else (None, None))
    if result is None:
        return []
    calls = optical_calls([(m.index_1based, m.frequency_cm1, None)
                           for m in parse_spectra_json(result).modes])
    rows = [{**c.to_wire(), "rel": c.rel, "words": c.words(),
             "phase": OPTICAL, "point": c.words(), "state": "pending",
             "done": False, "ended": False, "picked": None, "why": None}
            for c in calls]
    home = calc.home(stage)
    facts = _run_facts(calc, stage, carried=None,
                       deck=str(calc.job(stage).script))
    return with_queue(rows, queue_of(rows, facts, home.dir))


def _carried(calc, stage: str, point) -> bool:
    """Whether ``stage`` takes ``point`` over from the stage it continues
    from: its phase among those its prep recorded it takes over
    (`model.Job.carried`, `vibration_phases.carried_phases`) -- the
    relaxation for every later stage, the force constants for a *Refine
    Raman* stage (§ 5.9, § 5.12).  A stage not prepared takes nothing."""
    job = calc.job(stage)
    return job is not None and point.phase in (job.carried or ())


def _also_needs(calc, stage: str, run, index: dict):
    """What the run needs beyond its calls done: its finish step ended (the
    index's entry; one that exited non-zero is the run's state's own rule,
    `runpoints.run_state`) and its result on disk (§ 5.11, part 7)."""
    if (index.get("finish") or {}).get("ended") is None:
        return "the finish did not end"
    from ..runs import on_label_at
    if on_label_at(run, ROLE_SPECTRA) is None:
        return "the finish left no result at the run's root"
    return None


#: THE DECLARATION, named by the kind table's record (the pair's
#: ``points.declaration``): a SIESTA vibration run's points are its SIESTA
#: calls -- the relaxation's and the force constants' prepared, the optical
#: ones planned in the job.
POINTS = PointsOf(rung_points=_declared_rung_points,
                  points_in=_declared_points_in,
                  entry=_entry,
                  point_of=Call.from_entry,
                  must_hold=_must_hold,
                  start_of=_start_of,
                  verdict_counts=lambda point: phase(
                      point.phase).verdict_counts,
                  relaunch_of=lambda point: phase(point.phase).relaunch,
                  containers=_containers,
                  # EVERY STAGE RUNS ITS CALLS, its phases written by its prep.
                  runs_points=lambda calc, stage: True,
                  run_facts=_run_facts,
                  also_needs=_also_needs,
                  carried=_carried,
                  # WHAT IS TO COME, by the stage's weights (§ 5.12, part
                  # 0) -- the pick's own rule on the job, asked here.
                  queue=queue_of,
                  # WHAT A REFINE RAMAN STAGE NOT PLANNED YET WILL RUN.
                  to_come=_to_come)
