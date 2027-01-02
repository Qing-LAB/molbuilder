"""A SIESTA VIBRATION'S RUN OF POINTS, DECLARED -- its points are its
SIESTA calls (`engines/vibration-siesta-run.md`), and this is the declaration
the kind table's record names for the pair (``declaration``,
`execution/runs-of-points.md` § 2.2).

MODULE  spectra.vibration_points (floor 4, the declaration
        `jobset.points` reads): the phases, the calls and a call's entry are
        `siesta.vibration_phases`'s, which travels beside the job and holds
        no part of a higher floor; what a reader of the run's points asks is
        answered here, from the phases table (`PHASES`) and the stage's job
        (`Job.carried`, what it takes over) -- one phase named: the force
        constants, whose deck's `vibration` block a stage taking them over
        reads its own (:func:`_run_facts`), which go on over runs where a
        run stopped them (:func:`_continues_at`), and whose result is read
        across those runs (:func:`_parts_of`).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from ..calcdirs import RunPlace
from ..runfiles import (COORDINATES_FILE, ROLE_SPECTRA,
                        compose)
from ..runpoints import index_at
from ..siesta.vibration_phases import (FC, OPTICAL, Call, calls_of,
                                       must_hold, phase, point_entry)
from ..jobset.points import (Container, ContinuesAt, PartRead, PointsOf,
                             Start)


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
    """A CALL'S START AND NEEDS, its phase's row (`PHASES`;
    `engines/vibration-siesta-run.md` § 3): the seed -- the file of the phase
    it starts from -- from that phase's call where the run holds one, and the
    calls of the phases it needs."""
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
    (`engines/vibration-siesta-run.md` § 2): each planned phase the stage's job
    runs -- its folder, the call whose step plans its calls, the coordinates
    its planning writes into each, which a launch again copies into one it runs
    again; the pick walks its calls (`engines/vibration-raman.md` § 3)."""
    return tuple(Container(point=Call(p), planner=Call(rule.planned_by,
                                                       rule.planned_by),
                           inputs=(COORDINATES_FILE,))
                 for p in _job_phases(calc, stage)
                 if (rule := phase(p)).planned)


def _run_facts(calc, stage: str, *, carried, deck) -> dict:
    """The run's facts, for its index: the phases it walks (its job's row,
    `Job.phases`) -- what the count's words read -- and, where a launch
    again took the force constants over, the selection they applied, which
    the optical calls taken with them are its
    (`engines/vibration-siesta-run.md` § 7).  AND A STAGE THAT TAKES THE FORCE
    CONSTANTS OVER (`Job.carried`; `engines/vibration-raman.md` § 3) its own
    force-constant deck's `vibration` block, read off its prepared deck by the
    block's one reader (`deck_record.extract_vibration_record`): what its
    record step plans its optical calls by and its plugin writes the
    result by -- its own *Raman for*, *Raman step*, stage and temperature --
    never the
    block of the deck the call was computed with, which the folder taken over
    keeps as it ran.  ``deck`` is a prepared point's deck, its name the
    stage's."""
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


def _to_come(calc, stage: str, *, source=None) -> list:
    """WHAT A *REFINE RAMAN* STAGE NOT LAUNCHED YET, OR LAUNCHED TAKING
    THE FORCE CONSTANTS OVER AND NOT PLANNED YET, WILL RUN
    (`engines/vibration-raman.md` § 3, the queue row): its optical calls as its
    run will plan them -- the equilibrium and both calls of every mode of the
    force constants it takes over (:func:`_modes_taken`) -- each with its
    turn and its mode's weight, by the stage's `raman-order` as it is now and
    its own *Raman for*, read off its prepared force-constant deck
    (:func:`_run_facts`), through the kind table's record's ``queue`` part
    (`runs-of-points.md` § 2.1).  ``source`` the stage it takes them from, as
    its caller already read it -- its entry of the load's
    `displacement_sweep.stage_results` -- used only where it is of the run
    the rule names, else read (§ 3.2, note 2).  ``[]`` for a stage that takes
    no force constants over -- its modes are its own, to come -- and where no
    run of its source has them in hand yet, or the run that has holds no
    result."""
    from ..jobset.continuation import source_stage
    from ..jobset.points import record_part
    from ..runpoints import with_queue
    from ..siesta.vibration_phases import optical_calls
    if not _carried(calc, stage, Call(FC, FC)):
        return []
    src = source_stage(calc, stage)
    modes = _modes_taken(calc, src, source=source) if src is not None \
        else None
    if modes is None:
        return []
    calls = optical_calls([(m.index_1based, m.frequency_cm1, None)
                           for m in modes])
    rows = [{**c.to_wire(), "rel": c.rel, "words": c.words(),
             "phase": OPTICAL, "point": c.words(), "state": "pending",
             "done": False, "ended": False, "picked": None, "why": None}
            for c in calls]
    home, task = calc.home(stage), calc.task
    facts = _run_facts(calc, stage, carried=None,
                       deck=str(calc.job(stage).script))
    return with_queue(rows, record_part(task, "queue")(rows, facts,
                                                       home.dir))


def _modes_taken(calc, src: str, *, source=None):
    """THE MODES A *REFINE RAMAN* STAGE NOT PLANNED YET WILL RUN
    (`engines/vibration-raman.md` § 3.2, note 2): of ``src``, the stage it
    takes the force constants over from, its newest run whose force
    constants are in hand, by the one predicate over its rows
    (`siesta.vibration_phases.force_constants_in_hand`) -- every mode of that
    run's result, which launch's plugin writes as it fills a run that took
    them over.
    ``source`` -- ``src``'s entry its caller holds, its run's `RunResult`
    with its reading and its result read (`displacement_sweep.StageResult`)
    -- is taken and nothing read where its run is that run; otherwise each
    run's rows are this machine's one reading of it
    as it is shown (`continuation.points_shown`).
    ``None`` where no run has them in hand, or the run that has holds no
    result -- an older job's, said in its `no_result` sentence (*the
    definite rule*, `execution/job-system.md` § 5.3)."""
    from ..jobset.continuation import points_shown
    from ..paths import attempt_dir, attempts_in
    from ..runs import on_label_at
    from ..sidecars.spectra import parse_spectra_json
    from ..siesta.vibration_phases import force_constants_in_hand
    home = calc.home(src)
    got = source.got if source is not None else None
    for n in reversed(attempts_in(home.dir)):
        run = attempt_dir(home.dir, n)
        if (got is not None and got.run is not None
                and got.reading is not None
                and Path(got.run).resolve() == Path(run).resolve()):
            # THE RUN ITS CALLER READ: its reading's rows for the
            # predicate, its result's modes -- nothing read again.
            if not force_constants_in_hand(got.reading.rows):
                continue
            if source.result is not None:
                return source.result.modes
            return None
        if not force_constants_in_hand(points_shown(calc, src, run,
                                                    home.names).rows):
            continue
        result = on_label_at(run, ROLE_SPECTRA)
        return (parse_spectra_json(result).modes if result is not None
                else None)
    return None


def _carried(calc, stage: str, point) -> bool:
    """Whether ``stage`` takes ``point`` over from the stage it continues
    from: its phase among those its prep recorded it takes over
    (`model.Job.carried`, `vibration_phases.carried_phases`) -- the
    relaxation for every later stage, the force constants for a *Refine
    Raman* stage (§ 5.9, `engines/vibration-raman.md` § 3).  A stage not
    prepared takes nothing."""
    job = calc.job(stage)
    return job is not None and point.phase in (job.carried or ())


def _continues_at(calc, stage: str, point: Call, last
                  ) -> Optional[ContinuesAt]:
    """WHERE A FORCE-CONSTANT CALL GOES ON, continued from its last run --
    ``last``, its folder there (`engines/vibration-siesta-run.md` § 6): the
    first free atom its runs did not finish whole, counted over the call's
    parts (`siesta_vibration.call_parts`), written as the deck's ``FC.First``
    line (`siesta.vibration_deck.fc_first_line`) with its comment, *continues
    01_freq/run-0/fc: 8 of 12 free atoms done*, and said *8 of 12 free atoms
    done, goes on at SIESTA's atom 37 -- the stopped atom's 3 movements run
    again*.  Its runs holding no free atom whole, or every one, it cannot go
    on: it starts over, said with its reason.  The relaxation carries on from
    its files alone (``None``); an optical call, run again from its start, is
    never asked."""
    if point.phase != FC:
        return None
    from ..runrecord import RunRef
    from ..siesta.vibration_deck import fc_first_line
    from .siesta_vibration import call_parts
    parts = call_parts(Path(last) / Path(calc.job(stage).script).name)
    n_free = parts[-1].last - parts[0].first + 1
    done = sum(p.atoms for p in parts)
    call = RunRef.at(Path(calc.base).resolve(), Path(last).resolve())
    run = call.run_folder()
    over = f"{point.words()}, not done, start over -- "
    if done == 0:
        return ContinuesAt(f"{over}{run} finished none of them")
    if done >= n_free:
        return ContinuesAt(f"{over}every free atom is in {run}, but the call "
                           f"was not recorded done")
    at = parts[0].first + done
    how_far = f"{done} of {n_free} free atoms done"
    again = parts[-1].movements_after
    return ContinuesAt(
        f"{how_far}, goes on at SIESTA's atom {at}"
        + (f" -- the stopped atom's {again} movement"
           + (" runs" if again == 1 else "s run") + " again"
           if again else ""),
        line=fc_first_line(at, f"continues {call}: {how_far}"))


def _parts_of(folder) -> Tuple[PartRead, ...]:
    """THE RUNS A FORCE-CONSTANT CALL'S STEPS ARE READ ACROSS
    (`engines/vibration-siesta-run.md` § 6; `web/trajectory.md` § 4): of a call
    continued over runs, from each run before the one opened the steps its
    force constants are read from, as its part gives them
    (`siesta_vibration.CallPart.gives_steps`) -- then every step of the run
    opened after the call's reference; of one taken over, every run's.  A call
    one run computed, taken over or not, and every other call, its folder
    alone."""
    from ..calcdirs import where
    from ..runs import run_of
    from .siesta_vibration import call_parts
    folder = Path(folder).resolve()
    alone = (PartRead(folder),)
    run = run_of(folder)
    if (str(where(folder).point or "") != Call(FC, FC).rel or run is None
            or run.deck is None):
        return alone
    parts = call_parts(run.deck)
    if len(parts) == 1:
        return alone
    own = parts[-1].folder == folder
    out: List[PartRead] = []
    for p in (parts[:-1] if own else parts):
        if p.gives_steps is not None:
            out.append(PartRead(p.folder, first=p.gives_steps[0],
                                stop=p.gives_steps[1], output=p.output))
    if own:
        out.append(PartRead(folder, first=1 if out else 0))
    return tuple(out)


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
                  carried=_carried,
                  # WHAT A REFINE RAMAN STAGE NOT PLANNED YET WILL RUN, by
                  # the stage's weights (`engines/vibration-raman.md` § 3).
                  to_come=_to_come,
                  # WHERE THE FORCE CONSTANTS GO ON, and the runs they are
                  # read across (`engines/vibration-siesta-run.md` § 6).
                  continues_at=_continues_at,
                  parts_of=_parts_of)
