"""THE GATHER -- what a transport rung takes from the runs upstream, read
at its first launch or at a launch that gathers anew (`job-system.md` § 6.0;
`engines/transport.md` § 6.1): which file from which run
(:func:`gather_sources`, :func:`transport_inputs` -- three gates, each a
refusal naming what to do first) -- the pair's ``gather`` part, whose
answer the launch hands over with its record (`materialize.gather_into`,
`.gathered-from`).

A door: it answers and refuses, and writes only into the plan it is handed.
The ready door asks it what a first launch would take; the launch asks it,
then fills the run; prep asks it for the junction a transport calculation's
rungs describe, composed only while no stage is launched
(:func:`composed_for_prep`).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from .. import script_emit as _sc
from ..calcdirs import prepared_folder
from ..parse.dirs.job import LIVE_STATES
from ..deck_record import same_calculation
from ..runrecord import RunRef
from ..jobset.errors import PrepError, user_error_as_prep
from ..jobset.rung import citation_of
from .rung import (at_frame, at_point, transport_rung, transport_sources,
                   rung_spec)


class ReadOnce:
    """What one read reads for all its points: the junction, each rung's
    prepared points, and each rung's deck a run of it is compared with, by
    the point -- one deck for a rung that runs once, whichever point asks
    (`engines/transport.md` § 6.1) -- for a gather, and for what a
    calculation that reuses a finished one reads for all its groups
    (`reuse`, `engines/transport-reuse.md`).

    ``as_prepared`` -- a launch's read, and the ready door's of what a
    launch takes: a rung's deck is the one prep wrote for it
    (:func:`prepared_deck`), never one rendered again from the
    description (`job-system.md` § 3); else, a prep's, the one it renders
    now (:func:`rung_deck_now`)."""

    def __init__(self, calc, *, as_prepared: bool):
        self.calc = calc
        self.as_prepared = as_prepared
        self._junction = None
        self._frames = None
        self._decks: dict = {}
        self._points: dict = {}
        self._runs: dict = {}

    def junction(self):
        if self._junction is None:
            self._junction = composed_junction(self.calc)
        return self._junction

    def frames(self) -> int:
        """How many frames the junction holds, asked of the one door
        (`rung.frames_had`) once for all this read's points: before an
        extension's first prep that answer composes the finished junction."""
        if self._frames is None:
            from .rung import frames_had
            self._frames = frames_had(self.calc)
        return self._frames

    def deck(self, stage: str, point) -> str:
        """The deck a run of ``stage`` at ``point`` is compared with: the
        one prep wrote, read as prepared, else the one it renders now."""
        key = (stage, point)
        if key not in self._decks:
            self._decks[key] = (
                prepared_deck(self.calc, stage, point) if self.as_prepared
                else rung_deck_now(self.calc, stage, self.junction(),
                                   point=point))
        return self._decks[key]

    def points(self, stage: str) -> tuple:
        """``stage``'s prepared points, by the kind's declaration
        (`jobset.points.rung_points_of`: a prepared stage's as its row
        records them) -- ``()`` for a rung that runs once."""
        if stage not in self._points:
            from ..jobset.points import rung_points_of
            self._points[stage] = rung_points_of(self.calc, stage)
        return self._points[stage]

    def points_run(self, stage: str, run: Path):
        """An upstream run of points, read once for every point of the
        rung that takes it -- its one reading (`continuation.read_points`:
        pending, unreadable, or its points' state with its rows and launch
        record)."""
        key = (stage, run)
        if key not in self._runs:
            from ..jobset.continuation import read_points
            self._runs[key] = read_points(self.calc, stage, run)
        return self._runs[key]


def transport_inputs(calc, stage: str, *, point=None,
                     once: Optional[ReadOnce] = None
                     ) -> List[Tuple[RunRef, str]]:
    """What one attempt of ``stage`` takes from the runs upstream -- the
    § 4.2 DAG's inputs: ``[(the run it comes from, filename)]``, decided at the
    stage's first launch, or a launch that gathers anew (`job-system.md`
    § 6.0), and copied into its run (`materialize.gather_into`).

    A transport rung takes no ``--from`` (`continuation.cannot_be_named`):
    its sources are structural — fixed by the design's DAG, not named by a
    person — so what keeps it honest is not a name but three gates, per
    input, each a refusal naming what to do first (strict composition,
    transport never runs its pieces for you):

    * the upstream stage must have been PREPARED (its deck rendered);
    * its NEWEST run must have FINISHED -- the one rule every kind's default
      keeps (`job-system.md`, *The task*, D5): an older run never stands
      in, because a rung launched again is the run you mean;
    * that run must have run **the same engine input as the deck prep
      wrote for that rung** (:func:`prepared_deck`) -- never one rendered
      again from the description, which a prepared calculation does not
      need: a change since is said beside the launch, *changed since
      prepared*, never a refusal (`job-system.md` § 3) -- and hold the file
      (`engines/transport.md` § 6.1).

    A run that fails a gate is refused by name, with what to do.  What was
    taken from where lands in ``.gathered-from`` beside the copies, so a
    result can always say which electrode run fed it.  ``once`` is what the
    gather this belongs to reads for all its points (:class:`ReadOnce`).
    """
    from .stages import Point, inputs_of, point_key, run_folder_at
    from ..parse.dirs.job import COMPLETE, completeness_of

    base, task, jobset = Path(calc.base), calc.task, calc.jobset
    once = once if once is not None else ReadOnce(calc, as_prepared=True)
    inputs = inputs_of(task, stage)
    gathered: List[tuple] = []
    for upstream, filename in inputs:
        up_dir = calc.home(upstream).dir
        # AN UPSTREAM THAT RUNS PER POINT -- the device, for the
        # transmission -- is ONE RUN taken whole: its newest run, every point
        # done, the point this attempt is for read -- the same frame and the
        # same voltage (`engines/transport.md` § 2a.11) -- its points the
        # ones it was prepared at.
        up_points = once.points(upstream)
        # THE WAYS ON, by what the upstream rung's state says (§ 5.3: what
        # molbuilder prints, you can type): one not prepared is prepared and
        # launched; a prepared one is launched, or let finish, or -- to run
        # it as it is described now -- redone from the state saved before
        # its group's first launch (§ 5.0).
        from ..identity import TASK
        from ..jobset.commands import (block, launch_lines, launch_pending,
                                       redo_launched,
                                       run_first as _run_first)
        from ..jobset.continuation import read_run, state_remedy
        q2 = ("\n  (strict composition: transport never runs its "
              "pieces for you.)")
        redo = redo_launched(upstream, calc=calc)
        # PREPARED, by the plan's own answer, as the verb read it.
        if jobset is None or jobset.job(upstream) is None:
            raise PrepError(
                f"the {stage} stage consumes {filename} from {upstream}, "
                f"and {upstream} has not been prepared -- run it first --\n"
                + block(_run_first(upstream, calc=calc)) + q2)
        # THE NEWEST RUN, and only it (D5), by the layout's one answer
        # (`materialize.latest_attempt`): its completeness *complete*
        # (`parse.dirs.job.COMPLETENESS`) -- it finished: exit code 0 and
        # nothing in its output saying the engine stopped -- or the refusal
        # is worded by its state, as a stage's own default is
        # (`state_remedy`).
        from ..jobset.materialize import latest_attempt
        newest = latest_attempt(up_dir)
        if up_points and newest is not None:
            got = once.points_run(upstream, newest)
            if got.state == "unreadable":
                # A RECORD THAT DOES NOT READ is said in its reader's
                # words, as the refusal it is (`job-system.md` R-L21).
                raise PrepError(got.detail)
            if got.launch is None:
                # NEVER LAUNCHED, whatever its points' files: a run is
                # launched or it is not (`engines/transport.md` § 2a.11) --
                # a copy cut short reads so, its launch record written last.
                raise PrepError(
                    f"the {stage} stage takes {upstream}'s newest run, "
                    f"{newest.relative_to(base)}, whole -- and it has "
                    f"not been launched.  Launch it --\n"
                    + block(launch_pending(upstream,
                                           jobset.group_of(upstream),
                                           newest, base=base))
                    + q2)
            else:
                # THE ONE RULE the status door asks (`continuation.
                # points_state`), read once for every point here: a chain
                # that stopped is a run that ended with points not done,
                # never one still queued.
                st, rows = got.state, got.rows
                not_done = [f"{p['point']} ({p['why']})" for p in rows
                            if not p["done"]]
                if st in LIVE_STATES:
                    raise PrepError(
                        f"the {stage} stage takes {upstream}'s newest run, "
                        f"{newest.relative_to(base)}, whole -- and it is "
                        f"still {st} ({len(rows) - len(not_done)} of "
                        f"{len(rows)} points done).  Let it finish." + q2)
                if not_done:
                    raise PrepError(
                        f"the {stage} stage takes {upstream}'s newest run, "
                        f"{newest.relative_to(base)}, whole -- and its "
                        f"points {', '.join(not_done)} are short of done.  "
                        f"Launch "
                        f"it again: the next run takes the done points over "
                        f"and runs the rest --\n"
                        + block(launch_lines(TASK, upstream, base=base))
                        + q2)
        else:
            c, st, _v, d = (read_run(calc, upstream, newest)
                            if newest is not None
                            else (None, "pending", None, None))
            if completeness_of(st) != COMPLETE:
                # A RUN NOT LAUNCHED -- prep's, with its group; one a refused
                # send opened, alone again (D4) -- and one launched, again
                # alone.
                why, first = state_remedy(
                    c, st, block(launch_pending(
                        upstream, jobset.group_of(upstream),
                        newest,
                        base=base)
                        if st == "pending"
                        else launch_lines(TASK, upstream, base=base)),
                    detail=d)
                raise PrepError(
                    f"the {stage} stage consumes {filename} from "
                    f"{upstream}'s newest run"
                    + (f", {newest.relative_to(base)}," if newest else "")
                    + f" {why}.  {first}{q2}")
        # WHERE THE FILE IS: the run -- or, for an upstream that runs per
        # point, its point at this one (`stages.run_folder_at`, the one
        # answer the reuse decision asks too).
        where = run_folder_at(up_points, newest, point, rung=upstream,
                              downstream=True)
        if where is None:
            # THE WAYS ON, every one (`job-system.md`, *Changed after it
            # ran*): its runs hold no point asked for -- more voltages.
            from ..jobset.commands import ways_to_compute
            raise PrepError(
                f"{upstream}'s newest run, {newest.relative_to(base)}, holds "
                f"no point at {(point or Point()).words()}, which the "
                f"{stage} stage's point takes {filename} from.  To compute "
                f"it as described now, "
                + ways_to_compute(upstream, calc=calc, points=True))
        # THE SAME ENGINE INPUT, not the same bytes (`engines/transport.md`
        # § 6.1): what SIESTA reads of the deck that ran against the deck
        # prep wrote for the upstream rung -- a template changed since is
        # said beside the launch, never a refusal (`job-system.md` § 3) --
        # comments and molbuilder's records aside, an explicit engine
        # default the same as none; never which molbuilder wrote it
        # (`siesta.engine_input`).  THE UPSTREAM'S OWN POINT, the one
        # ``where`` holds: a rung that runs once ran at 0 V, on frame 0 --
        # one deck for every point asking; a rung of points, its point at
        # this frame and voltage -- a rung that runs once asking among them.
        differs = ran_otherwise(once, upstream, where, point=next(
            (q for q in up_points if point_key(q) == point_key(point)),
            None))
        if differs:
            raise PrepError(
                f"{upstream}'s newest run, {where.relative_to(base)}, did "
                f"not run what {upstream} is prepared to run -- "
                f"{'; '.join(differs)} -- so its "
                f"{filename} answers a different calculation.  To run it as "
                f"it is described now, {redo}")
        # ...AND HOLDS THE FILE (`engines/transport.md` § 6.1).
        if not (where / filename).is_file():
            raise PrepError(
                f"{upstream}'s newest run, {where.relative_to(base)}, did "
                f"not write {filename}: it finished without producing what "
                f"the {stage} stage consumes.  To run it again, {redo}")
        gathered.append((RunRef.at(base, where), filename))
    return gathered


def ran_otherwise(once: ReadOnce, stage: str, where: Path, *,
                  point=None) -> List[str]:
    """§ 6.1'S QUESTION, OF A RUN OF EITHER CALCULATION (`engines/
    transport.md` § 6.1, `engines/transport-reuse.md`): every difference
    between what the run in ``where`` ran -- a run, or a point of a run of
    points -- and ``stage``'s deck at ``point`` in ``once``'s calculation
    (:meth:`ReadOnce.deck`: the one prep wrote, read as prepared, else the one
    it renders now), through the one door of the same calculation
    (`deck_record.same_calculation`: the engine's reading, comments,
    molbuilder's records and the run settings aside); ``[]`` when it is the
    same calculation.  Asked by the gather of the runs upstream, and by a
    calculation that reuses a finished one of that calculation's runs
    (`reuse`)."""
    from ..runs import run_of
    now = once.deck(stage, point)
    # THE DECK THAT RAN, asked of its run's folder through the run door
    # (`runs.run_of`): a reader of a run takes the folder.
    run = run_of(where)
    ran = run.deck if run is not None else None
    if ran is None:
        return ["it holds no deck"]
    from ..engine_table import read_deck
    engine = once.calc.task.engine
    return same_calculation(engine, read_deck(engine, ran), now)


def gather_sources(calc, stage: str
                   ) -> List[Tuple[Optional[object], List[tuple]]]:
    """What this rung takes from the runs upstream -- ``[(point, [(source,
    filename), ...]), ...]``: one entry, ``point`` ``None``, for a rung that
    runs once; one per point for a rung that runs per point (its prepared
    points, `jobset.points.rung_points_of`), each gathered against **its own**
    point (the transmission at a frame and a voltage reads the device's
    point at that frame and voltage, never another's)
    (`engines/transport.md` § 2a.11).

    **Decided at the stage's first launch** (`job-system.md` § 6.0;
    recorded as `.gathered-from`), or at a launch that gathers anew
    (``--gather``): refused before anything is sent when an upstream is not
    done, or ran another engine input (:func:`transport_inputs`'s gates;
    strict composition).  Prep renders the decks without it: a
    deck is the reviewable artifact, whether or not the rungs before it have
    run.  Its points are the ones the rung was prepared at."""
    once = ReadOnce(calc, as_prepared=True)
    return [(pt, transport_inputs(calc, stage, point=pt, once=once))
            for pt in (once.points(stage) or (None,))]


def composed_junction(calc):
    """The junction this calculation is composed from -- its record beside
    ``task.json``, for the cited junction (`composed_for_prep` writes
    it before any rung's deck); read, never written: a record whose order a
    composition in memory finds is written by prep.  With no usable record,
    refused by its state, in the words prep says it with
    (:func:`no_usable_record`); a refusal of the composition's is
    said as the gather's (:class:`PrepError`), as every door that asks the
    gather catches it -- through the one read prep asks too
    (`transport.rung.junction_record`)."""
    from .rung import junction_record
    composed, why, root = junction_record(calc)
    if composed is None:
        raise PrepError(no_usable_record(calc, why, root=root,
                                         afresh=False))
    return composed


def composed_for_prep(calc, plan):
    """The junction a transport calculation's rungs describe: the record
    beside ``task.json`` when it is usable for THIS citation (the folder
    travels, `project-layout.md` § 2.1); an extension's, at its first prep,
    the junction its finished calculation ran or the frame set cited in its
    place, written here (`rung.junction_record`, `engines/transport-reuse.md`)
    -- else composed afresh from the projects tree, when no stage is launched.
    With a stage launched, the recorded junction is never replaced: its runs
    ran on it.  Refused otherwise, by state (:func:`no_usable_record`).

    Written into ``plan`` (`jobset.planned.Plan`), with everything else this
    prep writes, by one road (`transport.rung.written_and_read_back`)."""
    from .compose import compose_junction, read_provenance
    from .rung import (compose_refusals, junction_record,
                       written_and_read_back)
    base, task = calc.base, calc.task
    composed, why, root = junction_record(calc)
    try:
        if composed is not None:
            # A JUNCTION NOT YET HERE -- an extension's, taken from its
            # finished calculation at its first prep
            # (`engines/transport-reuse.md`) -- written here by the record's
            # one writer.
            here = read_provenance(base) is not None
            return (composed if here else written_and_read_back(
                base, composed, plan, root=root, task=task))
        refusal = no_usable_record(calc, why, root=root, afresh=True)
        if refusal is not None:
            raise PrepError(refusal)
        return written_and_read_back(
            base, compose_junction(citation_of(task), tree_root=root,
                                   engine=task.engine,
                                   swap_electrodes=task.swap_electrodes),
            plan, root=root, task=task)
    except compose_refusals() as exc:
        raise PrepError(str(exc)) from exc


def no_usable_record(calc, why, *, root, afresh: bool) -> "str | None":
    """Why this calculation's junction is not composed afresh, by its state
    -- in words, with the way on -- or ``None`` when it may be: no stage
    launched, the projects tree here, and ``afresh``.  ``why`` is the
    record read's reasons (`compose.load_compose_record`).  THE ONE
    COMPOSER of this refusal, asked by prep (:func:`composed_for_prep`) and
    by the gather, which never composes (``afresh`` false;
    `gather.composed_junction`)."""
    from ..runrecord import LaunchRecordError
    from ..jobset.commands import block, prep_group_lines, redo_launched
    from ..jobset.ready import launched_stage
    base, task = calc.base, calc.task
    reason = why[-1] if why else "there is no usable record"
    try:
        launched = launched_stage(calc)
    except LaunchRecordError as exc:
        return (f"this calculation's junction is not composed again: "
                f"{reason}.  And {exc}")
    if launched is not None:
        # A LAUNCHED STAGE RAN ON THE JUNCTION RECORDED: never replaced,
        # whatever made the record unusable.
        return (f"this calculation's junction is not composed again: "
                f"{reason}.  `{launched}` ran on the junction recorded, and a "
                f"launched stage's junction is never replaced"
                f"; to compose it again, "
                + redo_launched(launched, calc=calc))
    if root is None:
        return (f"this transport calculation cannot be composed here: "
                f"{reason}.  And {base} is not inside a projects tree, so the "
                f"citation {citation_of(task)!r} cannot be resolved to "
                f"compose afresh.  Prep once inside the tree that holds the "
                f"cited junction -- the record then travels with the folder"
                f".")
    if not afresh:
        numbers = calc.held("request").request.numbers
        return (f"this calculation's junction is not composed again here: "
                f"{reason}.  It is composed by a prep of the calculation's "
                f"groups --\n" + block(prep_group_lines(numbers, base=base)))
    return None


def rung_deck_now(calc, stage: str, composed, *, point=None) -> str:
    """The deck ``stage`` of ``calc`` renders NOW -- its text exactly as
    `prep task` writes it, from the calculation's template, junction and
    the rung's run card (`transport.rung.transport_rung`, `rung_spec`,
    `script_emit.render_deck`), and the person's own USER-CUSTOM zone of the
    deck prep wrote for it, which prep keeps when it writes the deck again
    (`script_emit.write_script`) -- so a keyword typed there is the same
    engine input in the run and now.  A transport deck records no machine
    sizing, so no allocation is needed to render it."""
    from ..jobset.model import Resources
    from ..resolve import card_settings
    base, task = calc.base, calc.task
    # THE RUNG'S RUN SETTINGS, as `prep task` takes them from its card.
    settings = card_settings(calc.request, stage)
    struct, config, state, _element = transport_rung(
        task, stage, composed, Resources(), template_text=calc.template_text,
        run_settings=settings)
    struct = at_frame(struct, point)
    # A TRANSMISSION POINT WHOSE GRID IS A FINISHED POINT'S OWN renders that
    # point's contours (`reuse.that_point`; `engines/transport-reuse.md`).
    from .window import window_rung
    from .reuse import that_point
    contours = (that_point(calc, point, at_point(config, point))
                if stage == window_rung() else None)
    spec, cfg = rung_spec(task, stage, struct, config, state, point,
                          citation=composed.provenance["kind"],
                          base=base, contours=contours)
    with user_error_as_prep():
        text = _sc.render_deck(spec, struct, cfg, stated=_element.stated,
                               dest_dir=base,
                               sources=transport_sources(
                                   _element, engine=task.engine)).text
    # THE ZONE PREP KEEPS: from the deck prep wrote for this rung -- in its
    # point's folder for a rung that runs per point (`prep`'s
    # `prepare_deck`, `script_emit.merge_user_custom_from_target`).
    job = calc.job(stage)
    if job is not None:
        text = _sc.merge_user_custom_from_target(
            text, _prepared_at(calc, stage, point) / job.script)
    return text


def _prepared_at(calc, stage: str, point) -> Path:
    """The folder prep wrote ``stage``'s deck at ``point`` in: its point's
    prepared folder for a rung that runs per point, else the stage's
    (`calcdirs.prepared_folder`, `Calculation.home`)."""
    home = calc.home(stage).dir
    return (prepared_folder(home, point.prepared) if point is not None
            else home)


def prepared_deck(calc, stage: str, point=None) -> str:
    """THE DECK PREP WROTE for ``stage`` at ``point``, as the engine reads
    it (`engine_table.read_deck`) -- what a run launched from that prep
    ran, and what a launch compares an upstream's run with
    (`engines/transport.md` § 6.1; `job-system.md` § 3).  A prepared
    stage's deck that is not there is refused, naming its prep."""
    from ..engine_table import read_deck
    from ..jobset.commands import block, prep_of
    deck = _prepared_at(calc, stage, point) / calc.job(stage).script
    if not deck.is_file():
        raise PrepError(
            f"{deck.relative_to(calc.base)} is not there -- the deck prep "
            f"wrote for {stage}; prepare it again --\n"
            + block(prep_of([stage], calc=calc)))
    return read_deck(calc.task.engine, deck)


__all__ = ["ReadOnce", "ran_otherwise", "gather_sources",
           "transport_inputs",
           "composed_junction", "composed_for_prep", "no_usable_record",
           "prepared_deck", "rung_deck_now"]
