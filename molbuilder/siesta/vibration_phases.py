"""A SIESTA VIBRATION AS ONE RUN OF POINTS -- the phases, each SIESTA call
a point of the run (`engines/vibration-siesta-run.md`; the framework,
`execution/runs-of-points.md`).

MODULE  siesta.vibration_phases (floor 1 + stdlib; travels in
        ``mb_vibration.pyz`` and ``mb_monitor.pyz``,
        `runwrap.members`; on the host alone, at prep, the count line's
        Raman step asks `template`, `units` and `vibration`)
ROLE    the one table of the phases (:data:`PHASES`): what each phase's
        deck is, what turns it on, where its calls' coordinates and start
        come from, what a call must hold to be done, which warm-files
        section it reads, which phases it needs, what a relaunch does with
        a call not done, and which phase's step plans its calls -- read by
        prep (the decks and run scripts), the pair's declaration
        (`spectra.vibration_points`: launch's walk, `status`) and the run's
        own python (its steps).  The call (:class:`Call`), a point of the
        run; a call's entry in the run's index (:func:`point_entry`), the
        one shape launch and the force constants' step write; and the
        count in the vibration's words (:func:`count_words`, the kind
        table's ``count`` part); the phases a stage runs, by name
        (:func:`phase_names`, the kind table's ``phases`` part), and those
        it takes over (:func:`carried_phases`, ``carried``); the stage a
        displacement sweep's or a *Refine Raman* stage continues from
        (:func:`continues_from`, the kind table's ``continues``); why a
        *Refine Raman* stage is a job of its own (:func:`own_job_words`,
        ``own_job``); what is to come -- the optical calls the pick
        would run, in order, by the stage's ``raman-order`` as it is now and
        its *Raman for* (:func:`queue_of`, the kind table's ``queue`` part:
        the pick's rule, composed wherever what is to come is said), its
        last pick recorded in the run's index (:func:`recorded_next`); a
        stage's weights read and written
        (:func:`stage_weights`, :func:`write_stage_weights`) and each
        mode's state and place (:func:`mode_queue`); each optical call's
        state, by its mode and side (:func:`side_states`); the force
        constants in hand (:func:`force_constants_in_hand`) and the
        planning run (:func:`planning_ran`), the one predicate and the one
        function every reader of a run asks.  The index
        itself, its stamps and its rules are every run of points'
        (`runpoints`).
USED-BY prep, through the rung (`spectra.siesta_rung`) and the engine's seam
        (`siesta.seam`: the phase a deck plays); `siesta.vibration_deck`;
        `siesta.engine_input` (``FC.First``, set aside from the same
        calculation);
        `spectra.vibration_points`; `spectra.siesta_vibration` (each
        call's state too, for the Raman phase); `spectra.raman` (a side's
        words, the states' one order); each call's state
        (:func:`side_states`) for the Raman view -- the Spectra page's load,
        `postprocess`, `spectra.export` and `spectra.raman_stages`;
        `spectra.displacement_sweep`, `spectra.raman_stages` and
        `vibration_frames` (a run's force-constant call, and its
        relaxation call -- `spectra.raman_stages` each mode's state and
        place too);
        `validation.spectra` (what a *Refine Raman* stage takes over);
        `postprocess` (the stage's weights, the next pick); the Spectra
        page's weights route (the writer);
        `jobset.model` (the relaxation, an older plan's reading);
        `tools/make_example_runs.py` (the calls a carried example keeps);
        the kind table's ``phases``, ``carried``, ``continues`` and
        ``own_job`` (the ladder and the grouping, of a description's stages
        and of a plan's rows), ``count`` and ``queue`` (the pick, the
        monitor and `status`, through the index's parts)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# TWO WAYS, because this module travels beside a job (`runwrap.members`),
# where the package is not installed.
try:                                       # inside molbuilder
    from ..calcdirs import RunPlace
    from ..paths import frame_index, frame_token
    from ..runfiles import (RAMAN_ORDER_FILE, SIESTA_DM, SIESTA_EPSIMG,
                            SIESTA_FC, compose)
    from ..runpoints import (AGAIN, COMING, CONTINUE, DONE, FAILED,
                             LEFT_OUT, NOT_DONE, NOT_RUN, TAKEN_OVER, Queue,
                             state_word, tally)
    from ..spectra.selection import optical_queue, read_order
    from ..units import (UNIT_ON_A_PAGE, finite_number, given_words,
                         size_words, whole_number)
    from ..parse.engines.siesta_grammar import (FC_STEP_PATTERN,
                                                fc_step_count)
except ImportError:                        # beside a job
    from calcdirs import RunPlace  # type: ignore[no-redef]
    from paths import frame_index, frame_token  # type: ignore[no-redef]
    from runfiles import (  # type: ignore[no-redef]
        RAMAN_ORDER_FILE, SIESTA_DM, SIESTA_EPSIMG, SIESTA_FC, compose)
    from runpoints import (  # type: ignore[no-redef]
        AGAIN, COMING, CONTINUE, DONE, FAILED, LEFT_OUT, NOT_DONE, NOT_RUN,
        TAKEN_OVER, Queue, state_word, tally)
    from mode_selection import (  # type: ignore[no-redef]
        optical_queue, read_order)
    from units import (  # type: ignore[no-redef]
        UNIT_ON_A_PAGE, finite_number, given_words, size_words,
        whole_number)
    from siesta_grammar import (  # type: ignore[no-redef]
        FC_STEP_PATTERN, fc_step_count)

#: The phases' names -- one spelling each, the folder below the stage and
#: below a run that holds the phase's deck, and a call's.
RELAX, FC, OPTICAL = "relax", "fc", "optical"

#: WHERE A CALL'S COORDINATES COME FROM where no call gives them: prep's
#: structure file (:attr:`PhaseRule.coordinates`, the relaxation's).
FROM_STRUCTURE = "structure"

#: THE ATOMS A FORCE-CONSTANT CALL MOVES, first and last -- SIESTA's deck
#: keywords (`read_options.F90`), one spelling for the deck's writer
#: (`siesta.vibration_deck`), its reader (`spectra.siesta_vibration`),
#: launch's line where a call continues over runs
#: (`siesta.vibration_deck.fc_first_line`) and SIESTA's reading of the same
#: calculation, which sets the first aside (`siesta.engine_input`;
#: `engines/vibration-siesta-run.md` § 6).
FC_FIRST, FC_LAST = "FC.First", "FC.Last"

#: AN OPTICAL CALL'S SIDE OF ITS MODE, by its sign, in words -- the one
#: spelling a call's words (:meth:`Call.words`) and the Raman view's side
#: not done (`spectra.raman`) say it by.
SIDE_WORDS = {+1: "+δQ", -1: "−δQ"}


@dataclass(frozen=True)
class PhaseRule:
    """One phase of the run (`engines/vibration-siesta-run.md` § 1 and § 3)."""
    name: str
    #: `spec_for`'s ``part`` -- which sections the phase's deck holds
    #: (`engines/vibration-siesta-run.md` § 4).
    part: str
    #: The rung role the phase's deck renders -- the catalogue's `stages`
    #: vocabulary (the kind table's vibration roles,
    #: `engines/vibration-siesta-run.md` § 9): the one link between a phase's
    #: folder name and the items its deck reads.
    role: str
    #: The catalogue item that turns the phase off, and the value that does:
    #: ``None`` for a phase that always runs.
    switch: Optional[Tuple[str, Any]]
    #: Where a call's coordinates come from: ``structure`` (prep's file),
    #: the ``relax`` call's output, or the ``fc`` call's modes (frame 0 the
    #: reference geometry, then ±δQ along every mode).
    coordinates: str
    #: The call whose file seeds this phase's calls -- ``(phase, suffix)``,
    #: the density the SCF starts from -- or ``None``.
    seed: Optional[Tuple[str, str]]
    #: Which step of a call's output holds the structure's own energy --
    #: ``-1`` its last (a relaxation's result), ``0`` its first (the force
    #: constants' reference geometry, frame 0, before the displaced ones):
    #: what the Makov-Payne script beside the deck reads (`makov_payne`).
    energy_step: int
    #: The files a call must hold to be done, by suffix on the label
    #: (`continuation.done`'s products); a relaxation holds none -- done is
    #: finished, converged or not (`engines/vibration-siesta-run.md` § 5).
    products: Tuple[str, ...]
    #: Whether a call's VERDICT counts toward done -- its SCF converged
    #: (`_run_ending.not_done_why`): not a relaxation's, done finished,
    #: converged or not (`engines/vibration-siesta-run.md` § 5 and § 6).  Read
    #: by this machine's done door (`spectra.vibration_points`), and copied
    #: into each call's entry in the run's index, which the job judges it by
    #: (`runpoints.rows_of`).
    verdict_counts: bool
    #: The warm-files section a call of this phase reads, launched again
    #: not done (`engines/vibration-siesta-run.md` § 6).
    warm_kind: str
    #: The phases a call of this one needs to have RAN
    #: (`engines/vibration-siesta-run.md` § 5; `runs-of-points.md` § 1.2).
    needs: Tuple[str, ...]
    #: What a launch again does with a call not done (`runs-of-points.md`
    #: § 1.2): runs it ``again`` from its start, or ``continue``s it from
    #: its own last state, its job's warm files handed over and, where its
    #: kind says it goes on, the line launch writes into its deck
    #: (`engines/vibration-siesta-run.md` § 6).
    relaunch: str = AGAIN
    #: The phase whose call's step PLANS this phase's calls in the job,
    #: each in a folder below a container named after the phase
    #: (`engines/vibration-siesta-run.md` § 3) -- ``None`` for a phase whose
    #: call prep prepares.
    planned_by: Optional[str] = None
    #: Whether a stage that CONTINUES FROM ANOTHER takes this phase's call
    #: over from that stage's run rather than computing it -- the
    #: relaxation a displacement sweep's later stage measures at, so every
    #: stage's force constants are taken at one geometry (§ 5.9;
    #: `engines/vibration-siesta-run.md` § 6); and the force constants a
    #: *Refine Raman* stage plans its own optical calls on
    #: (`engines/vibration-raman.md` § 3).
    carried: bool = False
    #: The catalogue item that makes a continuing stage take it over, and
    #: the value that does, as :attr:`switch` turns a phase off: ``None``
    #: for every stage that continues -- the relaxation; ``("raman_refine",
    #: True)`` -- the force constants, a *Refine Raman* stage's alone.
    carried_when: Optional[Tuple[str, Any]] = None

    @property
    def planned(self) -> bool:
        """Whether the phase's calls are planned in the job."""
        return self.planned_by is not None


#: THE TABLE (`engines/vibration-siesta-run.md` § 3, *Data, not code*): in the
#: order the walk runs them.
PHASES: Tuple[PhaseRule, ...] = (
    PhaseRule(RELAX, part="relax", role="relaxation",
              switch=("already_relaxed", True),
              coordinates=FROM_STRUCTURE, seed=None, energy_step=-1,
              products=(),
              verdict_counts=False, warm_kind="optimization", needs=(),
              relaunch=CONTINUE, carried=True),
    PhaseRule(FC, part="fc", role="force_constants", switch=None,
              coordinates=RELAX, seed=(RELAX, SIESTA_DM), energy_step=0,
              products=(SIESTA_FC,),
              verdict_counts=True, warm_kind="vibration", needs=(RELAX,),
              relaunch=CONTINUE,
              carried=True, carried_when=("raman_refine", True)),
    PhaseRule(OPTICAL, part="optical", role="optical",
              switch=("compute_raman", False),
              coordinates=FC, seed=(FC, SIESTA_DM), energy_step=-1,
              products=(SIESTA_EPSIMG,),
              verdict_counts=True, warm_kind="optical", needs=(FC,),
              planned_by=FC),
)


def phase(name: str) -> PhaseRule:
    """The phase named ``name``, refused by name when there is none."""
    for p in PHASES:
        if p.name == name:
            return p
    raise ValueError(f"no phase {name!r}: the phases are "
                     f"{', '.join(p.name for p in PHASES)}")


def phase_playing(role: Optional[str]) -> Optional[PhaseRule]:
    """The phase whose deck plays ``role`` -- each phase plays its own --
    or ``None`` for a deck that plays no phase's: an optimization's, a
    transport stage's, a benchmark trial's."""
    return next((p for p in PHASES if p.role == role), None)


def phases_on(cfg) -> Tuple[PhaseRule, ...]:
    """The phases a stage runs, by each row's switch read off the stage's
    resolved config ``cfg`` (`engines/vibration-siesta-run.md` § 1): a phase
    with no switch always; one whose switch holds its off value, not."""
    return tuple(p for p in PHASES
                 if p.switch is None
                 or getattr(cfg, p.switch[0], None) != p.switch[1])


def phase_names(cfg) -> Tuple[str, ...]:
    """The phases a stage runs, by name, read off its resolved config
    (:func:`phases_on`) -- what its job records (`model.Job.phases`) and
    what :func:`continues_from` reads: the kind table's ``phases`` part."""
    return tuple(p.name for p in phases_on(cfg))


def carried_phases(cfg) -> Tuple[str, ...]:
    """THE PHASES A STAGE TAKES OVER from the stage it continues from, by
    name, read off its resolved config ``cfg`` as :func:`phases_on` reads
    the phases it runs: each it runs whose row is carried, and whose
    :attr:`PhaseRule.carried_when` its config holds -- the relaxation for
    every later stage, the force constants for a *Refine Raman* stage
    (§ 5.9, `engines/vibration-raman.md` § 3) -- a planner only where the phase
    it plans runs: its calls are taken over to plan this stage's, and a stage
    that runs no optical phase plans none.  The kind table's ``carried`` part:
    what prep records on the stage's job (`model.Job.carried`), and what the
    stage a stage continues from is asked of (:func:`continues_from`)."""
    on = phases_on(cfg)
    plans = {p.planned_by for p in on if p.planned}
    planners = {p.planned_by for p in PHASES if p.planned}
    return tuple(p.name for p in on
                 if p.carried and (p.carried_when is None
                                   or getattr(cfg, p.carried_when[0], None)
                                   == p.carried_when[1])
                 and (p.name not in planners or p.name in plans))


def own_job_words(cfg) -> Optional[str]:
    """WHY A STAGE IS A JOB OF ITS OWN, read off its resolved config, or
    ``None`` -- the kind table's ``own_job`` part (`jobset.group.
    why_not_join`): a *Refine Raman* stage, which takes the force
    constants over (:func:`carried_phases`), so it is launched, read and
    stopped alone -- a person stops its job once the modes they care about
    are done (`engines/vibration-raman.md` § 4, item 2)."""
    if FC not in carried_phases(cfg):
        return None
    return ("refines the Raman on the force constants it takes over -- a "
            "job of its own, so it is launched, read and stopped alone "
            "(engines/vibration-raman.md § 4, item 2)")


def continues_from(stages, stage: str) -> Optional[str]:
    """THE STAGE A LATER STAGE CONTINUES FROM -- a displacement sweep's
    (§ 5.9) or a *Refine Raman* stage's (`engines/vibration-raman.md` § 3); the
    kind table's ``continues`` part -- with ``stages``, ``[(name, the phases it
    runs, the phases it takes over)]`` in ladder order, as its config switches
    them on (:func:`phase_names`, :func:`carried_phases`, asked by the ladder,
    `jobset.ladder.stage_before`).  The first stage, where it runs a phase the
    later stage takes over -- the relaxation, so a sweep's later stage measures
    at the first stage's geometry; the force constants, which a *Refine Raman*
    stage plans its optical calls on; ``None`` for the first stage, and for a
    stage that takes over nothing its first stage runs (a sweep's, both stated
    relaxed)."""
    names = [n for n, _p, _c in stages]
    if stage not in names or names.index(stage) == 0:
        return None
    _n, _runs, takes = stages[names.index(stage)]
    first_runs = set(stages[0][1])
    return names[0] if set(takes) & first_runs else None


@dataclass(frozen=True)
class Call:
    """ONE SIESTA CALL OF THE RUN -- a point of it (`jobset.points`): its
    phase, and for an optical call which frame it is -- ``name`` its
    folder's (``f000``, ``f001``, …), the mode (1-based; ``None`` for frame
    0, the equilibrium), the side (+1 / −1 / 0), the mode's frequency and
    the displacement ``δQ`` (amu½·Å).  A relaxation's and the force
    constants' ``name`` is the phase's own.  ``name`` ``None`` is the
    phase's folder as prep writes it -- its deck and run script, what every
    call of the phase copies (`engines/vibration-siesta-run.md` § 2)."""
    phase: str
    name: Optional[str] = None
    mode: Optional[int] = None
    side: Optional[int] = None
    frequency_cm1: Optional[float] = None
    dq_amu12_ang: Optional[float] = None
    #: How many calls the phase holds, said in the call's words, never part
    #: of which call it is.
    of: Optional[int] = field(default=None, compare=False)

    @property
    def rel(self) -> str:
        """Its folder below the stage or a run: the phase's own name for the
        relaxation, the force constants and a phase folder; ``optical/f001``
        for an optical call."""
        if self.name is None or self.name == self.phase:
            return self.phase
        return f"{self.phase}/{self.name}"

    @property
    def prepared(self) -> str:
        """Its prepared folder below the stage -- the phase's, which holds
        the deck and run script every call of the phase runs
        (`runs-of-points.md` § 1.1)."""
        return self.phase

    def words(self) -> str:
        """The call as a message names it: *the relaxation*, *the force
        constants*, *the equilibrium*, *mode 7 (4271 cm⁻¹), +δQ*."""
        if self.phase == RELAX:
            return "the relaxation"
        if self.phase == FC:
            return "the force constants"
        if self.mode is None:
            return "the equilibrium"
        side = SIDE_WORDS[+1 if (self.side or 0) > 0 else -1]
        # A WHOLE NUMBER OF WAVENUMBERS: a mode a hair below zero reads 0,
        # never "-0".
        freq = (f" ({int(round(self.frequency_cm1))} "
                f"{UNIT_ON_A_PAGE['cm-1']})"
                if self.frequency_cm1 is not None else "")
        return f"mode {self.mode}{freq}, {side}"

    def to_wire(self) -> Dict[str, Any]:
        """The call on the wire -- one form for every answer that names a
        point: ``{phase, call, mode, side, frequency_cm1, dq_amu12_ang,
        words}``, ``words`` the call as :meth:`words` names it, which a page
        shows as sent (`web/results.md` § 2.5: one wording); ``frame``,
        ``of`` and ``bias_v`` beside them, as every point's wire form
        carries them (`transport.stages.Point.to_wire`) -- a frame index for
        an optical call, no voltage."""
        frame = (frame_index(self.name) if self.phase == OPTICAL and self.name
                 else None)
        return {"phase": self.phase, "call": self.name, "mode": self.mode,
                "side": self.side, "frequency_cm1": self.frequency_cm1,
                "dq_amu12_ang": self.dq_amu12_ang, "words": self.words(),
                "frame": frame, "of": self.of, "bias_v": None}

    def facts(self) -> Dict[str, Any]:
        """What the call is, as its entry in the run's index keeps it
        (`runs-of-points.md` § 2.3, ``facts``)."""
        return {"name": self.name, "mode": self.mode, "side": self.side,
                "frequency_cm1": self.frequency_cm1,
                "dq_amu12_ang": self.dq_amu12_ang}

    @classmethod
    def from_entry(cls, entry: Dict[str, Any], *, of: Optional[int] = None
                   ) -> "Call":
        """The call an entry of the run's index is."""
        f = entry.get("facts") or {}
        return cls(phase=str(entry["phase"]), name=f.get("name"),
                   mode=f.get("mode"), side=f.get("side"),
                   frequency_cm1=f.get("frequency_cm1"),
                   dq_amu12_ang=f.get("dq_amu12_ang"), of=of)


# --------------------------------------------------------------------- #
#  A call in the run's index (`runpoints`)                               #
# --------------------------------------------------------------------- #

def optical_calls(modes) -> List[Call]:
    """THE OPTICAL CALLS A RUN PLANS -- the one layout
    (`engines/vibration-siesta-run.md` § 3; `engines/vibration-raman.md` § 3):
    frame 0 the equilibrium, then each of ``modes`` -- ``(mode, frequency_cm1,
    dq_amu12_ang)`` in mode order, ``dq`` ``None`` where it is not known yet --
    pushed +δQ, then −δQ, each folder named by its place (`paths.frame_token`).
    Asked by the force constants' planning on the job
    (`spectra.siesta_vibration`) and for a stage not launched yet
    (`spectra.vibration_points`)."""
    calls = [Call(OPTICAL, frame_token(0), mode=None, side=0)]
    for mode, freq, dq in modes:
        for side in (+1, -1):
            calls.append(Call(OPTICAL, frame_token(len(calls)),
                              mode=int(mode), side=side,
                              frequency_cm1=float(freq),
                              dq_amu12_ang=(float(dq) if dq is not None
                                            else None)))
    return calls


def calls_of(index: Dict[str, Any]) -> List[Call]:
    """Every call the run's index lists, in its order, each with how many
    its phase holds."""
    rows = index.get("points") or []
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["phase"]] = counts.get(r["phase"], 0) + 1
    return [Call.from_entry(r, of=counts[r["phase"]]) for r in rows]


#: WHY THE PICK LEAVES A CALL OUT (`runs-of-points.md` § 1.2, *The kind's
#: pick*, rule 5; `engines/vibration-raman.md` § 3): the vibration's reason,
#: carried by the index's ``pick_ended`` to the shared close.
LEFT_OUT_WHY = "its mode is off"


def raman_for(facts) -> Optional[Dict[str, Any]]:
    """*RAMAN FOR* AS THE RUN ASKS IT -- ``{modes, freq_min_cm1,
    freq_max_cm1}``: as its planning recorded it (the index's facts'
    ``selection``, `asked`), else as the stage's force-constant deck states
    it, for a run not planned yet (``vibration``'s ``raman``, the
    declaration's `run_facts`); ``None`` where neither says."""
    facts = facts or {}
    asked = (facts.get("selection") or {}).get("asked")
    if asked:
        return dict(asked)
    raman = (facts.get("vibration") or {}).get("raman")
    return ({k: raman.get(k) for k in ("modes", "freq_min_cm1",
                                       "freq_max_cm1")}
            if raman else None)


def queue_of(rows, facts, stage_dir) -> Queue:
    """WHAT IS TO COME (`runs-of-points.md` § 1.2, *The kind's pick*, rule
    4; `engines/vibration-raman.md` § 3): the optical calls the pick would run,
    in the order it would run them -- by the stage's ``raman-order`` in
    ``stage_dir``, read now (:func:`stage_weights`), and the run's *Raman for*
    (:func:`raman_for`) -- over ``rows``, the run's (`runpoints.rows_of` on the
    job; `continuation.point_rows` here), each ``ended`` and ``picked`` as they
    stand; beside each optical call its mode's weight and where that comes
    from, and what is to come of it in words (``coming``: *weight 2 (its line),
    next*; *weight 0 (Raman for), off*).  The one composer, the kind table's
    ``queue`` part, asked each time what is to come is said: on the job
    through `runpoints.rows_and_queue` -- the pick's step
    (`spectra.siesta_vibration`), the monitor's line and every event's count
    -- and here through the record's part (`continuation.points_state`,
    launch's dry pick, a stage not planned yet).  It travels and reads
    nothing but the stage's file."""
    weights, _skipped = stage_weights(Path(stage_dir))
    calls = [{"rel": r["rel"], "mode": r.get("mode"), "side": r.get("side"),
              "frequency_cm1": r.get("frequency_cm1"),
              "ended": bool(r.get("ended")), "picked": r.get("picked")}
             for r in rows if r.get("phase") == OPTICAL]
    order, beside = optical_queue(calls, weights, raman_for(facts))
    # WHAT IS TO COME OF EACH CALL, in words (`engines/vibration-raman.md`
    # § 3.1, item 5): its mode's weight and where from; its place -- next, then
    # its number in what is to come -- or *off*, a call still to pick of a mode
    # at 0.
    turns = {rel: k for k, rel in enumerate(order)}
    for c in calls:
        b = beside.setdefault(c["rel"], {})
        k = turns.get(c["rel"])
        place = ("next" if k == 0 else f"#{k + 1} to run" if k is not None
                 else "off" if not c["ended"] and c["picked"] is None
                 and b.get("weight") == 0 else None)
        said = ([f"weight {float(b['weight']):g} ({b['weight_from']})"]
                if "weight" in b else []) + ([place] if place else [])
        if said:
            b[COMING] = ", ".join(said)
    return Queue(turns=tuple(order), why_left_out=LEFT_OUT_WHY,
                 none_left=(f"no mode on is left to run: raise a weight in "
                            f"{Path(stage_dir).name}/{RAMAN_ORDER_FILE}"),
                 beside=beside)


#: A MODE'S STATE, OF ITS CALLS' -- after *done* (both), the first a call of
#: it holds, *left out* first (a mode with a side left out reads *left out*
#: everywhere) -- the one order, which the Raman view's side not done asks
#: too (`raman.raman_view_of`); else *queued* (`engines/vibration-raman.md`
#: § 3.2).
MODE_STATE_ORDER = (LEFT_OUT, FAILED, NOT_RUN, NOT_DONE, "running")


def mode_queue(calls) -> List[Dict[str, Any]]:
    """EACH MODE'S WEIGHT, STATE AND PLACE, of its calls (`engines/
    vibration-raman.md` § 3.2, *a mode's state and place*; `web/spectra.md`
    § 3.4) -- ``calls`` the stage's rows as the queue lays it on them
    (`runpoints.with_queue`): each optical call's ``mode``, its state
    (`runpoints.state_word`), ``turn``, ``weight``, ``weight_from`` and
    ``raman_for``.  Each mode, by number: its weight, where from and its *Raman
    for* weight; its ``state`` -- *done* where both calls are, else *left out*
    where either is, else the first of :data:`MODE_STATE_ORDER` a call of it
    holds, else *queued*; its ``place`` -- the modes ranked by the first of
    their calls with a turn, ``next`` then ``2``, ``3``, …; else ``off`` for a
    mode not done at weight 0; else ``None``, a mode with no call to come.  The
    equilibrium is no mode: its turn is not counted."""
    by_mode: Dict[int, List[Dict[str, Any]]] = {}
    for c in calls:
        if c.get("phase") == OPTICAL and c.get("mode") is not None:
            by_mode.setdefault(int(c["mode"]), []).append(c)
    first_turn = {m: min(c["turn"] for c in cs if c.get("turn") is not None)
                  for m, cs in by_mode.items()
                  if any(c.get("turn") is not None for c in cs)}
    rank = {m: k for k, m in enumerate(sorted(first_turn,
                                              key=lambda m: first_turn[m]))}
    out = []
    for m in sorted(by_mode):
        cs = by_mode[m]
        words = [state_word(c) for c in cs]
        state = (DONE if all(w == DONE for w in words) else
                 next((w for w in MODE_STATE_ORDER if w in words), "queued"))
        lead = cs[0]
        weight = lead.get("weight")
        place = ("next" if rank.get(m) == 0 else
                 str(rank[m] + 1) if m in rank else
                 "off" if state != DONE and weight == 0 else None)
        out.append({"index_1based": m, "weight": weight,
                    "weight_from": lead.get("weight_from"),
                    "raman_for": lead.get("raman_for"),
                    "state": state, "place": place})
    return out


def side_states(rows) -> Dict[Tuple[Optional[int], int], str]:
    """EACH OPTICAL CALL'S STATE AS THE RUN'S CALLS ANSWER IT
    (`engines/vibration-raman.md` § 2, § 3.2; `execution/running-a-job.md`
    § 4.2) -- by its mode and side, the equilibrium ``(None, 0)``, each its
    point's own word (`runpoints.state_word`) -- of ``rows``: the rows of
    the run's one reading on this machine (`continuation.PointsReading`'s:
    a call its ended walk never reached *not run*), or the job's rows
    (`runpoints.rows_of`); ``()`` for a run of one, no call's state, each
    such side *not ended* where a view says it; every door hands its run's.
    What the Raman view says a side with no result by, and the modes
    computed are counted by (`results.modes_computed`)."""
    return {(int(r["mode"]) if r.get("mode") is not None else None,
             int(r.get("side") or 0)): state_word(r)
            for r in rows if r.get("phase") == OPTICAL}


def force_constants_in_hand(rows) -> bool:
    """WHETHER THE RUN'S FORCE CONSTANTS ARE IN HAND
    (`engines/vibration-siesta-run.md` § 8): its `fc` call done by the one
    done rule (§ 6) -- computed in this run or taken over from an earlier
    one -- among ``rows``, either rows :func:`side_states` takes.  The one
    predicate the run's plugin `spectrum`, the pair's
    ``no_result``, the run's count (:func:`count_words`) and the Raman
    queue's newest run ask, none spelling it again."""
    return any(r.get("done") for r in rows if r.get("phase") == FC)


def planning_ran(rows, facts) -> bool:
    """WHETHER THE RUN'S PLANNING OF ITS OPTICAL CALLS HAS RUN
    (`engines/vibration-siesta-run.md` § 8): its force constants in hand
    (:func:`force_constants_in_hand`) and the planning's record written in
    the index's facts (``facts``' ``selection``).  Before it -- a *Refine
    Raman* stage's taken-over `fc` call not planned yet, or a run stopped
    before its planning -- the Raman phase is *empty* and no call is
    planned.  Asked by the writer and the run's count (:func:`count_words`)."""
    return (force_constants_in_hand(rows)
            and (facts or {}).get("selection") is not None)


def write_stage_weights(stage_dir: Path, weights) -> Path:
    """A STAGE'S WEIGHTS, WRITTEN (`engines/vibration-raman.md` § 3.2, *the
    weights written*; `web/spectra.md` § 3.4): its ``raman-order`` replaced
    whole -- a line per mode with a weight, by mode number, ``weights``
    ``{mode: weight or None}``, a mode with ``None`` no line, so *Raman for*
    weighs it; comments the file held not kept (the person, 2026-12-20).  The
    one writer beside the one reader (:func:`stage_weights`), through
    `persist.write_bytes`, so the pick never reads half a file.  Refused by
    name (``ValueError``), before anything is written, what the file's grammar
    refuses: each mode read by the one whole-number door
    (`units.whole_number`), each weight by the one number door
    (`units.finite_number`), the text composed read back by the file's one
    reader (`spectra.selection.read_order`) -- a line it would skip, a weight
    not a number from 0, refused.  Returns the file written."""
    try:                                   # inside molbuilder
        from ..persist import write_bytes
    except ImportError:                    # beside a job
        from persist import write_bytes  # type: ignore[no-redef]
    meant: Dict[int, float] = {}
    for raw_mode, raw_weight in weights.items():
        mode = whole_number(raw_mode, "a mode", 1)
        if raw_weight is None:
            continue
        weight = finite_number(raw_weight)
        if weight is None:
            raise ValueError(f"mode {mode}'s weight is a number from 0; "
                             f"got {given_words(raw_weight)}")
        meant[mode] = weight
    lines = []
    for mode, weight in sorted(meant.items()):
        said = f"{weight:g}"
        lines.append(f"{mode} {said if float(said) == weight else repr(weight)}"
                     f"\n")
    text = "".join(lines)
    _weights, skipped = read_order(text)
    if skipped:
        raise ValueError(f"{skipped[0]!r} is no line {RAMAN_ORDER_FILE} "
                         f"reads: a mode is a whole number from 1, its "
                         f"weight a number from 0")
    return write_bytes(Path(stage_dir) / RAMAN_ORDER_FILE,
                       text.encode("utf-8"))


def stage_weights(stage_dir: Path) -> Tuple[Dict[int, float], List[str]]:
    """THE WEIGHTS A STAGE'S ``raman-order`` GIVES ITS MODES
    (`engines/vibration-raman.md` § 3.1, item 2), with the lines of it read
    wrong (`spectra.selection.read_order`): the file in the stage's folder, on
    the machine it is read on, read again each time it is asked -- ``({}, [])``
    with no file, every mode weighing as *Raman for* picks it.  Asked by
    :func:`queue_of` and by a script (`postprocess.read_raman_order`)."""
    order = Path(stage_dir) / RAMAN_ORDER_FILE
    return (read_order(order.read_text(encoding="utf-8", errors="replace"))
            if order.is_file() else ({}, []))


def must_hold(call: Call, label: str) -> List[Tuple[str, str]]:
    """What a call must hold to be done, each with the words its absence is
    said in: its phase's products, named on the label
    (`runfiles.compose`); none for a relaxation, done finished
    (`engines/vibration-siesta-run.md` § 5)."""
    return [(compose(label, suf), compose(label, suf))
            for suf in phase(call.phase).products]


def point_entry(call: Call, label: str) -> Dict[str, Any]:
    """THE CALL'S ENTRY in the run's index, as launch and the force
    constants' step write it (`runpoints.add_point`; `runs-of-points.md`
    § 2.3): its folder and words, its phase -- its round too -- what it
    must hold and whether its verdict counts, what it is.  Its needs, its
    planner and where it was taken over from are the writer's."""
    return {"rel": call.rel, "words": call.words(), "phase": call.phase,
            "round": call.phase, "must_hold": must_hold(call, label),
            "verdict_counts": phase(call.phase).verdict_counts,
            "facts": call.facts()}


def count_words(rows, facts) -> str:
    """THE RUN'S COUNT in the vibration's words (the kind table's
    ``count`` part, `runs-of-points.md` § 4.7): *relax taken over · fc
    taken over · optical 7 of 51 done (4 taken over, 2 failed, 40 left
    out) · next mode 12 (1580 cm⁻¹), +δQ (weight 2) · 3 modes on left* --
    the calls taken over, and those that ended without being done, each
    said where there are any; a planned phase with no call yet, where the
    run walks it (``facts``' ``phases``), *after fc* -- or, its planning
    done and recorded (``facts``' ``selection``), *no call planned*; then,
    from the rows' turns (§ 1.2, *The kind's pick*, rule 4), the next call
    -- the first by its turn -- with its mode's
    weight, and how many modes on are left: after the walk ends, as a
    launch again would run them.  ``rows`` are the job's
    (`runpoints.rows_and_queue`) or `status`'s (`continuation.points_state`)
    -- their turns composed from the stage's file as it is now, on either
    side."""
    phases = tuple((facts or {}).get("phases") or ())
    parts: List[str] = []
    by: Dict[str, list] = {}
    for r in rows:
        by.setdefault(r["phase"], []).append(r)
    for p in PHASES:
        got = by.get(p.name)
        if not got:
            if p.planned and by and p.name in phases:
                # BEFORE THE CALL THAT PLANS IT, or after it with no call
                # planned -- the planning's answer, recorded
                # (`engines/vibration-siesta-run.md` § 7): a planner taken over
                # that has not planned this run's calls yet is still before it
                # (`engines/vibration-raman.md` § 3): the one function of
                # the planning run (:func:`planning_ran`).
                planned = planning_ran(rows, facts)
                parts.append(f"{p.name}: no call planned" if planned
                             else f"{p.name}: after {p.planned_by}")
            continue
        n_done = sum(bool(r["done"]) for r in got)
        taken, failed, not_run, not_done = tally(got)
        left_out = sum(1 for r in got if r.get("state") == LEFT_OUT)
        if len(got) == 1:
            # ONE CALL: its own word (`runpoints.state_word`), or taken
            # over (`job-system.md` § 5.4, *the count*).
            parts.append(f"{p.name} "
                         + (TAKEN_OVER if taken else state_word(got[0])))
        else:
            notes = ([f"{taken} {TAKEN_OVER}"] if taken else []) + (
                [f"{failed} {FAILED}"] if failed else []) + (
                [f"{not_run} {NOT_RUN}"] if not_run else []) + (
                [f"{not_done} {NOT_DONE}"] if not_done else []) + (
                [f"{left_out} {LEFT_OUT}"] if left_out else [])
            parts.append(f"{p.name} {n_done} of {len(got)} {DONE}"
                         + (f" ({', '.join(notes)})" if notes else ""))
    # WHAT IS TO COME, from the rows' turns (`engines/vibration-raman.md`
    # § 3.1, item 5): the first by its turn, in its own words with its mode's
    # weight, and the modes on with a call still to come -- a call the pick
    # named has none.  By its turn alone: for an ended walk, what a launch
    # again would run, whatever each call's state now.
    coming = sorted((r for r in rows if r.get("turn") is not None),
                    key=lambda r: int(r["turn"]))
    if coming:
        first = coming[0]
        parts.append(f"next {first.get('words') or first['rel']}"
                     + (f" (weight {float(first['weight']):g})"
                        if first.get("weight") is not None else ""))
        on = {r.get("mode") for r in coming if r.get("mode") is not None}
        if on:
            parts.append(f"{len(on)} mode{'' if len(on) == 1 else 's'} on "
                         f"left")
    return " · ".join(parts) if parts else "no call yet"


def recorded_next(facts) -> Optional[Dict[str, Any]]:
    """THE PICK THE RUN'S INDEX RECORDS (the pick's step, its facts'
    ``next``): ``{call, mode, weight}`` -- the optical call's folder name
    below ``optical/``, its mode (``None`` the equilibrium) and its mode's
    weight then -- or ``None``: while the run goes, the call running.  Read
    by a script (`postprocess.next_optical_call`)."""
    got = (facts or {}).get("next")
    return dict(got) if got else None


#: AN .EPSIMG ROW'S BYTES PER COLUMN, as SIESTA writes it list-directed:
#: the photon energy, then eps2 per spin channel, 26 characters each and the
#: line's end -- 53 bytes a row with one channel, measured on the CO2
#: end-to-end run (2,650,217 bytes over 50,009 lines, 2026-10-26).
EPSIMG_COLUMN_BYTES = 26


def run_size_words(cfg, n_free: int, n_modes: int, *,
                   takes_over_from: Optional[str] = None) -> str:
    """THE COUNT AND THE SIZES OF THE RUN the stage's settings make, in
    words -- what prep says beside the wall (`engines/vibration-siesta-run.md`
    § 9): the relaxation up to ``relax_steps`` geometry steps; the force
    constants ``1 + 6·n_free`` SCFs -- each a phase the stage takes over
    (:func:`carried_phases`) said taken over from the stage ``takes_over_from``
    names, where its launch takes it (the relaxation of a displacement sweep's
    later stage, § 5.9; the force constants too of a *Refine Raman* stage,
    `engines/vibration-raman.md` § 3), and counted only as a launch ``--cold``
    would run it; Raman ``1 + 2·N`` calls planned, ``N`` every one of the
    ``n_modes`` the run reports (prep's count, the rank rule,
    `validation.spectra.modes_of`) -- the modes *Raman for* picks on, the rest
    off, unless the stage's ``raman-order`` says otherwise
    (`engines/vibration-raman.md` § 3); each ``.EPSIMG``'s size from its photon
    energies (``Optical.Energy.Maximum`` over a step of ``Optical.Broaden /
    10``, `Src/optical.F`), and the Raman step each call is pushed by.  Only
    the phases the settings turn on (:func:`phases_on`).  The wall stays the
    person's: nothing here judges it."""
    def _n(k: int, word: str) -> str:
        return f"{k} {word}{'s' if k != 1 else ''}"
    on = {p.name for p in phases_on(cfg)}
    # WHAT THE STAGE TAKES OVER from the stage its launch continues from
    # (§ 5.9, `engines/vibration-raman.md` § 3), in the one composer's words --
    # said at prep, inside molbuilder only -- each phase counted as a launch
    # --cold would run it.
    from ..runrecord import took_over_said
    taken = set(carried_phases(cfg)) if takes_over_from else set()

    def _said(name: str, own: str) -> str:
        return (took_over_said([name], f"`{takes_over_from}`", would=True)
                + f" (with --cold, {own})" if name in taken
                else f"{name} {own}")
    parts = []
    if RELAX in on:
        parts.append(_said(RELAX, f"up to {int(cfg.relax_steps)} geometry "
                                  f"steps"))
    parts.append(_said(FC, f"{_n(fc_step_count(n_free), 'SCF')} (1 + "
                           f"{len(FC_STEP_PATTERN)} × "
                           f"{_n(n_free, 'free atom')})"))
    if OPTICAL in on:
        # THE RAMAN STEP, in its one wording (`vibration.raman_step_words`,
        # which reads the fraction under its own rule alone) -- on the host,
        # at prep alone: the displacement in the catalogue's own unit
        # (`units.length_ang`).
        from ..template import catalogue, one
        from ..units import length_ang
        from ..vibration import raman_step_words
        pushed = "each mode's two pushed by " + raman_step_words(
            str(cfg.raman_step),
            delta_ang=length_ang(cfg.fc_displacement, one(
                catalogue(), "fc_displacement", engine="siesta").unit),
            zero_point_fraction=float(cfg.raman_step_zero_point_fraction))
        # WHICH ARE ON, in the setting's own name (`template.setting_label`).
        from ..template import setting_label
        kept = ("every mode on" if str(cfg.raman_modes) == "all" else
                f"the modes within the {setting_label('raman_modes')} range "
                f"on, the rest off")
        calls = (f"{_n(1 + 2 * n_modes, 'call')} planned (1 + 2 × "
                 f"{_n(n_modes, 'mode')}, {pushed}; {kept} unless the "
                 f"stage's {RAMAN_ORDER_FILE} says otherwise)")
        broaden = float(cfg.optical_broaden)
        if broaden > 0:
            rows = int(round(float(cfg.optical_energy_max)
                             / (broaden / 10.0))) + 1
            # A FILE'S SIZE, in the one spelling (`units.size_words`).
            one_file = size_words(rows * (2 * EPSIMG_COLUMN_BYTES + 1))
            more = size_words(rows * EPSIMG_COLUMN_BYTES)
            calls += (f", each {SIESTA_EPSIMG} about {one_file} ({rows:,} "
                      f"photon energies, one spin channel; {more} more "
                      f"with two)")
        parts.append(f"optical {calls}")
    return "the run: " + " · ".join(parts)


def force_constants_call(run_dir) -> Path:
    """THE FORCE-CONSTANT CALL of the run at ``run_dir`` -- its folder below
    the run (`Call.rel`): the call whose deck measured the force constants
    and which leaves the engine's `.FC` (`engines/vibration-siesta-run.md`
    § 2), the one a reader of the run's force constants or of the deck they
    were measured with takes (the sweep summary, a mode's frame set)."""
    return RunPlace.of(run_dir).point(Call(FC, FC).rel)


def relaxation_call(run_dir) -> Path:
    """THE RELAXATION CALL of the run at ``run_dir`` -- its folder below the
    run (`Call.rel`): the call whose deck relaxed the structure the force
    constants were measured at (`engines/vibration-siesta-run.md` § 1), the one
    a reader of the settings it was relaxed with takes (a mode's frame set,
    `engines/vibration-frames.md` § 1).  Its own, or one taken over."""
    return RunPlace.of(run_dir).point(Call(RELAX, RELAX).rel)


__all__ = ["RELAX", "FC", "OPTICAL", "FROM_STRUCTURE", "FC_FIRST", "FC_LAST",
           "SIDE_WORDS", "PhaseRule", "PHASES",
           "phase",
           "phases_on", "phase_names", "carried_phases", "own_job_words",
           "continues_from",
           "Call", "calls_of", "optical_calls",
           "must_hold",
           "point_entry", "count_words", "run_size_words",
           "force_constants_call", "relaxation_call", "LEFT_OUT_WHY",
           "raman_for", "queue_of", "recorded_next", "stage_weights",
           "MODE_STATE_ORDER", "mode_queue", "side_states",
           "force_constants_in_hand", "planning_ran",
           "write_stage_weights"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.calcdirs",
                "molbuilder.parse.engines.siesta_grammar",
                "molbuilder.paths",
                "molbuilder.persist",
                "molbuilder.runfiles",
                "molbuilder.runpoints",
                "molbuilder.spectra.selection",
                "molbuilder.units")
