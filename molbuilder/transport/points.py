"""A TRANSPORT RUNG'S RUN OF POINTS, DECLARED -- a frame of the cited set
and a voltage each, decided at prep (`engines/transport.md` § 2a.11), and
this is the declaration the kind table's record names for the pair
(``declaration``, `execution/runs-of-points.md` § 2.2).

MODULE  transport.points (floor 4, the declaration `jobset.points` reads):
        the points the description gives a rung, their folders, what each
        must hold and hands on are `transport.stages`'s, which lower floors
        read; a prepared rung's points are the ones its prep wrote (its
        row's ``point_folders``); what a reader of a run's points asks is
        answered here, from them.
"""
from __future__ import annotations

from pathlib import Path

from .stages import (STAGE_FACT, Point, hands_on, must_hold,
                     points_in, described_points)
from ..jobset.points import PointsOf, Start


def _declared_points_in(calc, stage: str, run):
    """A run's points (`stages.points_in`): of the rung's prepared points
    (:func:`_declared_rung_points`), those it holds."""
    return points_in(_declared_rung_points(calc, stage), run)


def _deck_text(deck):
    """A deck's text, its includes read in (`parse.fdf.read_deck`)."""
    from ..parse.fdf import read_deck
    return read_deck(Path(deck))


def _frames(calc, stage: str, *, read=None) -> int:
    """How many frames ``stage``'s points are taken over: the junction's
    (`rung.frames_had`) -- ONLY A RUNG THAT RUNS PER POINT ASKS, its frames
    possibly the citation's whole frame set read -- else one."""
    from .rung import frames_had
    from .stages import per_point_rungs
    return (frames_had(calc, read=read) if stage in per_point_rungs()
            else 1)


def _described_rung_points(calc, stage: str, *, read=None):
    """THE POINTS THE DESCRIPTION GIVES ``stage`` NOW (`PointsOf.
    described`): its frames and voltages (`stages.described_points`) -- what
    a prep writes a deck for, and what *Changed since prepared* compares the
    prepared ones with (`prepared_with.differences`)."""
    return described_points(calc.task, stage,
                            frames=_frames(calc, stage, read=read))


def _declared_rung_points(calc, stage: str, *, read=None):
    """THE RUNG'S PREPARED POINTS (`PointsOf.rung_points`), in the listing
    order -- frames outer, each frame's voltages as the description listed
    them at its prep: a prepared stage's as its row records them
    (`Job.point_folders`) -- what prep wrote, whatever the description
    holds since (`job-system.md` § 3).  A rung prepared to run once has
    none -- ``null`` recorded, read as ``()``.  A stage not prepared, the
    description's (:func:`_described_rung_points`).
    The junction's frames are read for every prepared rung of points, one
    that runs once too: its record is refused once such a rung is prepared
    (`engines/transport.md` § 1.1, *The composition record*).  ``calc``'s plan
    as the caller holds it: a prep's, its rows merged in."""
    job = calc.job(stage)
    if job is None:
        return _described_rung_points(calc, stage, read=read)
    frames = _frames(calc, stage, read=read)
    return tuple(Point.of_folder(rel, of=frames)
                 for rel in job.point_folders or ())


def _entry(calc, stage: str, point: Point, deck) -> dict:
    """The point's entry in the run's index (`runs-of-points.md` § 2.3):
    its words, the rung its one phase, its voltage its round, and what it
    is -- its frame and voltage, and the energy grid its deck describes
    (`energies.deck_window`), what a transmission round's outcome puts its
    printed energies on."""
    from .energies import deck_window
    return {"words": point.words(), "phase": stage, "round": point.round,
            "facts": {**point.facts(),
                      "window": (list(deck_window(_deck_text(deck)) or ())
                                 or None)}}


def _must_hold(calc, stage: str, point, folder, deck=None):
    return must_hold(stage, calc.task.label, folder, base_dir=calc.base,
                     deck_text=_deck_text(deck) if deck is not None else None)


def _start_of(calc, stage: str, point: Point, points) -> Start:
    """A POINT'S START (`engines/transport.md` § 2a.9, § 2a.11): the closest
    voltage computed before it IN ITS FRAME -- of the points before it in
    the listing, the nearest in volts, the later on a tie (the SIESTA
    manual: "copy the TSDE from the closest, previously, calculated bias")
    -- and the files the rung hands on (`stages.hands_on`: the device's
    ``.TSDE``); it needs that point.  A frame's first voltage, and every
    point of a rung that hands nothing on (the transmission), starts from
    what its run gathered: frames never start from one another."""
    hand = hands_on(stage, calc.task.label, calc.base)
    if not hand:
        return Start()
    mine = [q for q in points if q.frame == point.frame]
    earlier = mine[:mine.index(point)]
    if not earlier:
        return Start()
    prior = min(reversed(earlier),
                key=lambda q: abs(float(q.volts) - float(point.volts)))
    return Start(source=prior, files=tuple(hand), needs=(prior,))


def _run_facts(calc, stage: str, *, carried, deck) -> dict:
    """The run's facts, for its index (`runs-of-points.md` § 2.3): what its
    points compute (the kind table's ``computes``), the leads' pair and
    each lead as their ``TS.Elecs`` blocks name them, the spin the decks
    state (`conductance.spin_of`) and the frames' weights, where the cited set
    states them (`frameset.read`) -- what a round's outcome reads."""
    from ..frameset import read as read_frame_rows
    from ..parse.fdf import parse_fdf_params
    from ..jobset.errors import PrepError
    from .compose import recorded_junction
    from .conductance import spin_of
    from .rung import compose_refusals
    from .transiesta import LEAD_NAMES, LEAD_PAIR
    try:
        recorded = recorded_junction(Path(calc.base))
    except compose_refusals() as exc:
        # A JUNCTION THAT DOES NOT READ, the launch's refusal in its
        # reader's words (`jobset.points.PointsOf.run_facts`).
        raise PrepError(str(exc)) from None
    rows = (read_frame_rows(recorded.structure) if recorded is not None
            else None)
    return {"computes": STAGE_FACT[stage], "pair": LEAD_PAIR,
            "leads": list(LEAD_NAMES),
            "spin": spin_of(parse_fdf_params(_deck_text(deck),
                                             source=Path(deck).name)),
            "weights": (list(rows.weights) if rows is not None
                        and rows.weights is not None else None)}


#: THE DECLARATION, named by the kind table's record (the pair's
#: ``points.declaration``): a transport rung's points are a frame of the
#: cited set and a voltage each, decided at prep.
POINTS = PointsOf(rung_points=_declared_rung_points,
                  described=_described_rung_points,
                  points_in=_declared_points_in,
                  entry=_entry,
                  point_of=Point.from_entry,
                  must_hold=_must_hold,
                  start_of=_start_of,
                  run_facts=_run_facts,
                  # A RUNG THAT RUNS ONCE runs at 0 V and no frame
                  # (`engines/transport.md` § 2a.10).
                  one_point=Point)
