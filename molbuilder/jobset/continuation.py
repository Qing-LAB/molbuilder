"""What a stage continues from -- which run, and what that run was
(`execution/job-system.md` § 5.4): the stage before it in an
independent ladder; the first stage, for a displacement sweep's later stage,
whose relaxation it takes over (`engines/vibration.md` § 5.9).

**Module:** L2 (jobset).  ONE answer, asked by `launch` at a stage's first
launch (`job-system.md` § 6.0) -- the default, or what a run named by
``--from`` is -- and by `status` through the ready door, so none says a
different thing about the same run.
Reads the folder, and writes nothing but a run's end, once, through the run door
(`runs.concluded`); raises nothing the person can fix -- a refusal is an answer, which
`launch` turns into its own error and `status` prints; a bug raises.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, List, NamedTuple, Optional, Tuple

from ..calcdirs import RunPlace, where
from ..identity import TASK
from ..runrecord import CONTINUES_FROM, LaunchRecordError, RunRef
from .ladder import independent, inputs_of, stage_before


@dataclasses.dataclass(frozen=True)
class Continuation:
    """WHICH RUN A STAGE CONTINUES FROM, and what that run was -- printed by
    the launch that takes it and recorded in the decision ledger."""
    #: The stage the run belongs to.
    stage: str
    #: Its attempt, from the calculation folder (``01_coarse/run-0``).
    source: str
    #: The stage before it, newest (the default) -- or named by ``--from``.
    by_default: bool
    #: The line its conclusion said (`runrecord.ending`), or ``None``: the
    #: run has not ended on its own.
    concluded: Optional[str]
    #: Its run state, `run_status`'s word (finished, failed, running, ...).
    state: Optional[str]
    #: What the run says it converged, in the status column's words --
    #: ``geometry NO``, ``SCF yes`` -- from the same reading as its state
    #: (:func:`read_run`); ``None`` where it says neither.
    converged: Optional[str]
    #: What it carries into the attempt: the files, by the pair's rule
    #: (`model.warm_carry`) of what the run holds -- counted against the
    #: stage's job -- or, for a run of points, the points its kind carries,
    #: in their words (`ready.first_launch_takes`, ``points``); ``None``
    #: until then.
    carries: Optional[Tuple[str, ...]] = None
    #: Whether ``carries`` are points it takes over -- a run of points --
    #: not files it copies.
    points: bool = False
    #: Its state's detail, read with it (:func:`read_run`) -- what the
    #: opener says beside the state where it refuses a launch again from a
    #: run still going, handed it with the state by `submit._launch_again`
    #: (`materialize.prepare_attempt`, `continuation_files`; R-L47).
    detail: Optional[str] = None
    #: The stage's OWN latest run: a stage launched again (:func:`relaunch`;
    #: `job-system.md` § 5.4, *A stage launched again*).
    own: bool = False
    #: A run of points launched again: its kind's unit (*point*, *call*,
    #: `kind_table.run_of_points`), in which its line says what its walk
    #: takes from that run -- never *continues from*, which its launch
    #: records only where it takes something (`runs-of-points.md` § 3).
    unit: Optional[str] = None
    #: A run of points launched again: the calls not done in that run that
    #: its walk continues from the warm files they left there, or starts
    #: over, each ``(its words, where it goes on)`` (:func:`resumed_in`) --
    #: said after what it takes over.
    resumes: Tuple[Tuple[str, object], ...] = ()
    #: Where the stage it continues from stands in the ladder, in words --
    #: *the stage before it*, or *the first stage* a sweep's later stage
    #: continues from (:func:`_relation`).
    relation: str = "the stage before it"

    def line(self, copied=(), *, would: bool = False, warned=None) -> str:
        """``continues from 01_coarse/run-0 (the stage before it; concluded
        rc=0 at ...; geometry yes): copied H2.XV, ...`` -- what both doors
        print; ``would``, a preview's: what it would copy -- or, for a run of
        points (``points``), the points it would take over, by the one
        composer (`runrecord.took_over_said`); a run of points launched
        again (``unit``), *would take over every call done in 02_freq/run-0
        (its own latest run; …)*.  ``warned`` is ``{name:
        why}`` for a copied file written as its run ended
        (`HandOver.written_as_ended`, `running-a-job.md` § 3.6), said after
        the file's name."""
        from ..runrecord import took_over_said
        from .commands import every_done_in, resumed_from_it
        warned = warned or {}
        facts = [("named" if not self.by_default else
                  OWN_LATEST if self.own else self.relation),
                 _what_it_is(self.concluded, self.state)]
        if self.converged is not None:
            facts.append(self.converged)
        if self.unit is not None:
            verb = "would continue" if would else "continued"
            return (took_over_said([every_done_in(self.unit, self.source)],
                                   would=would)
                    + f" ({'; '.join(facts)})"
                    + (f"; {resumed_from_it(self.resumes, verb=verb)}"
                       if self.resumes else ""))
        head = f"{CONTINUES_FROM} {self.source} ({'; '.join(facts)})"
        if not copied:
            return head
        if self.points:
            return f"{head}: {took_over_said(copied, would=would)}"
        return (head + f": {'would copy' if would else 'copied'} "
                + ", ".join(n + (f" -- WARNING: {warned[n]}"
                                 if n in warned else "")
                            for n in copied))

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        # ITS STATE'S DETAIL is for the opener's refusal (R-L47), not a fact
        # the ledger or Task setup records.
        d.pop("detail")
        return d

    def ledger_facts(self) -> dict:
        """The decision-ledger line's facts -- the run's stage as
        ``from_stage``, beside the stage being prepared.  What came across is
        the line's ``copied``, read off the attempt opened."""
        d = self.as_dict()
        d["from_stage"] = d.pop("stage")
        d.pop("carries", None)
        d.pop("points", None)
        d.pop("unit", None)
        d.pop("resumes", None)
        d.pop("relation", None)
        return d


def _what_it_is(concluded: Optional[str], state: Optional[str],
                detail: Optional[str] = None) -> str:
    """A run's conclusion, in words: its marker's line when it concluded --
    FAILED beside it when its run failed -- else what its state says; a
    run whose records do not read, in the status door's words
    (``detail``) where the caller holds them."""
    if concluded is not None:
        return ("concluded " + concluded).strip() + (
            ", FAILED" if state == "failed" else "")
    if state == "unreadable":
        return detail or ("its records do not read -- whether it ran "
                          "cannot be told")
    return {"pending": "NOT launched yet",
            "queued": "NOT concluded -- queued",
            "running": "NOT concluded -- still running"}.get(
        state, "NOT concluded -- stopped without its conclusion marker")


def done(folder, names, *, base, launched_in=None, must_hold=(),
         verdict_counts: bool = True, st=None) -> Tuple[bool, str]:
    """THE DONE-DOOR (`engines/transport.md` § 2a.11): whether the run, or a
    swept run's point, in ``folder`` is DONE -- ``(True, "done")`` -- or what
    it is instead, in the run door's words.  Done is three facts, all read
    from the folder's own files: it **finished** -- the one status door's
    completeness, *complete* (`parse.dirs.job.COMPLETENESS`; the user,
    2026-10-06: "the handover should call a unified api that tells the true
    status of previous stage that views all facts from exit code, log
    etc."); its run **converged** where it has an SCF or a
    relaxation (the same scan, `RunStatus.verdict`); and it **holds**
    what it must -- ``must_hold``, ``[(product, words)]``, its kind's
    declaration's (`points.PointsOf.must_hold`; a transport rung's,
    `transport.stages.must_hold`): what the rungs downstream take from it,
    and where it shares energies, its ``shared/`` with its ``.copied-from``
    (`engines/transport-reuse.md`).  ``base`` is the calculation's folder, and
    ``launched_in`` the folder the run's launch record lies in when not
    ``folder`` (a point's run's folder; `runs.concluded`).  ``verdict_counts``
    False where the kind says a point's verdict is not its done -- a
    vibration's relaxation call, done finished, converged or not
    (`points.PointsOf.verdict_counts`).  A point whose own step failed
    concluded failed, so finished says it (`execution/runs-of-points.md`
    § 4.1).  What a finished point lacks is said in the one rule's words
    (`_run_ending.not_done_why`), which the job's side asks too
    (`runpoints.rows_of`).  ``st``: the folder's state where the caller read it
    already, through the run door (`runs.concluded`)."""
    from ..parse.dirs.job import COMPLETE
    from ..parse.engines._run_ending import holds, not_done_why
    from ..runs import concluded
    folder = Path(folder)
    if not folder.is_dir():
        return False, "not opened"
    if st is None:
        st = concluded(folder, names, base=base, launched_in=launched_in)
    if st.state in ("pending", "queued"):
        # NOTHING RAN HERE YET: not done, in the run door's word for where
        # it stands -- queued in a launched walk, pending before a launch.
        return False, st.state
    if st.completeness != COMPLETE:
        return False, st.detail or st.state
    why = not_done_why(st.verdict, counts=verdict_counts,
                       missing=[words for product, words in must_hold
                                if not holds(folder, product)])
    if why:
        return False, why
    return True, "done"


class RunRead(NamedTuple):
    """:func:`read_run`'s answer, each field read by its name."""
    concluded: Optional[str]
    state: Optional[str]
    converged: Optional[str]
    detail: Optional[str]


def read_run(calc, stage: str, attempt: Path, *,
             shown: bool = False) -> RunRead:
    """``(concluded, state, converged, detail)`` of one run of ``stage``
    of ``calc``, the calculation whole as the verb opened it (A16) --
    ``detail`` the status door's own words for the state -- the
    line its conclusion said, through the one door (`runrecord.ending`;
    ``None`` when it has not ended on its own), its state through the one
    door (`parse.dirs.run_status`) and what it says it converged, from
    that same reading in the status column's words
    (`RunStatus.converged_words`, `model/parse.md` § 2b P-S4: one reader
    per question) -- never a second parse of its output.  A RUN OF POINTS
    -- its root a container (`calcdirs`) -- holds no conclusion marker of
    its own: its state is its points' (:func:`read_points`), what it
    concluded the words its points ended in, and what it converged the
    status column's one rule over its points
    (:meth:`PointsReading.converged`).  ``shown``: a run of points as a view
    shows it (:func:`points_shown`)."""
    return _read(calc, stage, attempt, points_shown(calc, stage, attempt)
                 if shown and where(attempt).of_points else None)[0]


def _read(calc, stage: str, attempt: Path, reading=None
          ) -> "Tuple[RunRead, Optional[PointsReading], Any]":
    """:func:`read_run`'s answer, the run of points' reading it was read
    from (``None`` for a run of one) and a run of one's state as the run
    door answered it (`runs.RunStatus`; ``None`` for a run of points) --
    what :func:`run_result` hands on, so a run is read once per answer.  A
    run of points' ``reading`` its caller holds already is taken, never read
    again.  A run of one is read by its own handle (`runs.run_of`: its own
    names -- a benchmark trial's its trial's label, `paths.trial_label` --
    and `runs.state_of`)."""
    from ..runs import place_of, run_of, state_of
    from ..runrecord import ending
    if where(attempt).of_points:
        from ..parse.dirs.job import FINAL_STATES
        got = (reading if reading is not None
               else read_points(calc, stage, attempt,
                                calc.home(stage).names))
        state, detail = got.state, got.detail
        return RunRead((detail if state in FINAL_STATES else None), state,
                       got.converged(calc.task, stage), detail), got, None
    # ITS STATE, through the one door, asked with its launch record -- a
    # record that does not read is the state `unreadable`, said, never taken
    # for a run that stopped (`runs.concluded`, which asks the scheduler
    # once where it can, `running-a-job.md` § 4.2).
    run = run_of(attempt)
    if run is None:
        return RunRead(None, "unreadable", None, place_of(attempt).problem or (
            f"{attempt} does not say it is a run of this calculation")), \
            None, None
    st = state_of(run)
    return RunRead(ending(attempt, run.names.stem).line, st.state,
                   st.converged_words, st.detail), None, st


@dataclasses.dataclass(frozen=True)
class RunResult:
    """A RUN'S RESULT, WITH ITS STATE (`execution/running-a-job.md` § 4.2,
    *What a run's result is fit for*): ``run``, the run's folder (``None``
    for a stage with no run yet); its ``state`` and ``detail``, read first
    (:func:`read_run`), and what it says it converged, ``converged``, in the
    status column's words (`RunStatus.converged_words`, a run of points'
    by its points' one rule); what its result is fit for, ``completeness``
    (`parse.dirs.job.COMPLETENESS`); ``path``, the result read after it --
    ``None`` where it holds none, and where its completeness is *none*, no
    result to read; ``reading``, a run of points' one reading
    (:func:`read_points`), ``None`` for a run of one; and ``status``, a run
    of one's state as the run door answered it (`runs.RunStatus`) -- what
    its record is composed from (`runs.record_of(run, status=)`) -- as
    ``reading`` keeps a run of points', ``None`` for a run of points."""
    run: Optional[Path]
    state: Optional[str]
    detail: Optional[str]
    completeness: str
    path: Optional[Path]
    reading: Optional["PointsReading"] = None
    converged: Optional[str] = None
    status: Any = None

    @property
    def state_not_complete(self) -> dict:
        """THE RUN'S STATE BESIDE ITS RESULT, where that result is not
        *complete* -- ``{state, detail}``, ``{}`` for a run that finished
        (`running-a-job.md` § 4.2, *What a run's result is fit for*): what a
        record or a view carries beside a result it shows -- the sweep's
        stages, the Raman across the stages -- said wherever it is printed
        or shown."""
        from ..parse.dirs.job import COMPLETE
        if self.completeness == COMPLETE:
            return {}
        return {"state": self.state, "detail": self.detail}


def run_result(calc, stage: str, run, role: Optional[str] = None,
               reading: Optional["PointsReading"] = None) -> RunResult:
    """``run``'s RESULT, ITS STATE FIRST -- the one function every reader of
    a run's result asks (`execution/architecture.md` § 3.2): its state
    through the one door whichever kind (:func:`read_run`: a run of points
    by its points, a run of one by the run door) -- a run of points'
    ``reading`` its caller holds taken, never read again, as
    :func:`stage_rows` takes one -- then, where its completeness is not
    *none*, the file in ``role`` on the label (`runs.on_label_at`: a run's
    own folder, or a run of points' root) or, no role, the file the run
    opens (`runs.openable`).  ``calc`` is the calculation as the verb opened
    it (A16).  Raises what the description's and the records' readers raise
    (:func:`unreadable`)."""
    from ..parse.dirs.job import NO_RESULT, completeness_of
    from ..runs import on_label_at, openable
    run = Path(run)
    got, reading, status = _read(calc, stage, run, reading)
    state, detail = got.state, got.detail
    fit = completeness_of(state)
    path = None
    if fit != NO_RESULT:
        found = (on_label_at(run, role) if role is not None
                 else openable(run)[0])
        path = Path(found) if found is not None else None
    return RunResult(run=run, state=state, detail=detail, completeness=fit,
                     path=path, reading=reading, converged=got.converged,
                     status=status)


def stage_result(calc, stage: str, role: Optional[str] = None,
                 reading: Optional["PointsReading"] = None) -> RunResult:
    """THE STAGE'S RESULT -- :func:`run_result` of its newest run
    (`materialize.latest_attempt`), the one answer to *this stage's
    result*; before its first run, no run, no state and no result.
    ``reading`` that newest run's reading, where its caller holds it --
    handed only for that run (the Spectra load's, `web/spectra.md` § 7)."""
    from ..parse.dirs.job import NO_RESULT
    from .materialize import latest_attempt
    run = latest_attempt(calc.home(stage).dir)
    if run is None:
        return RunResult(run=None, state=None, detail=None,
                         completeness=NO_RESULT, path=None)
    return run_result(calc, stage, run, role, reading=reading)


def stage_shown(calc, stage: str, role: Optional[str] = None,
                reading: Optional["PointsReading"] = None) -> RunResult:
    """THE STAGE'S RESULT AS A VIEW SHOWS IT -- :func:`stage_result`, a run of
    points read by :func:`points_shown` (``reading``, where its caller holds
    that already)."""
    from .materialize import latest_attempt
    run = latest_attempt(calc.home(stage).dir)
    if reading is None and run is not None and where(run).of_points:
        reading = points_shown(calc, stage, run)
    return stage_result(calc, stage, role, reading=reading)


def source_stage(calc, stage: str) -> Optional[str]:
    """THE STAGE ``stage``'s FIRST LAUNCH CONTINUES FROM BY DEFAULT -- the
    one door every reader asks (`job-system.md` § 5.4): prepared, what its
    prep resolved and its job records (`Job.continues_from`), so its launch
    and every page that says what it will take read what prep wrote, never
    the description again; not prepared yet, as its prep will resolve it,
    from the description as it stands (`ladder.stage_before`).
    ``calc`` is the calculation as the verb read it (A16) -- a prep's, its
    plan as the prep leaves it, so a stage it is preparing reads its own
    new job.  ``None``: it builds on no stage's run.  Raises ``ValueError``
    -- the person's to act on (:func:`unreadable`) -- for a stage not
    prepared whose description does not resolve, in its reader's words."""
    job = calc.job(stage)
    if job is not None:
        return job.continues_from
    return stage_before(calc.task, stage, calc.template_text)


def continuation_answer(calc, stage: str, *, from_attempt=None,
                        cold: bool = False
                        ) -> Tuple[Optional[Continuation], Optional[str]]:
    """``(continuation, refusal)`` for ``stage`` (`job-system.md` § 5.4).

    First, what cannot be taken at all is refused, before anything is
    written (:func:`cannot_be_named`): a run that is not one of this
    calculation's, ``--from`` with ``--cold``, and ``--from`` for a stage
    whose input is its kind's (a transport rung, a vibration's first
    stage).  **Named** (``--from``): taken as said -- what the run was is
    read and reported; `prepare_attempt` refuses only what cannot be done
    (no restart files in it; a run of points, none of the points its kind
    carries done, `ready.first_launch_takes`).  **By default**, for a
    stage that continues (:func:`source_stage`: an independent ladder's,
    the stage before it; a displacement sweep's later stage, the first): the
    NEWEST attempt of that stage, which must have finished -- its
    completeness *complete* (`parse.dirs.job.COMPLETENESS`) -- an older one
    never stands in, because a stage
    re-launched to tighten is the run the person means.
    Otherwise the refusal, worded by what the run's state says and naming
    the commands that work.  ``(None, None)`` for ``--cold``, a stage that builds on no
    stage before it, the first stage, a stage that starts clean, and one
    the description does not hold (which prep refuses at its checkpoint 2).

    ``calc`` is the calculation as the verb read it (A16) -- prep's, with
    its plan as prep's overlay leaves it (`Calculation.as_planned`)."""
    from ..identity import stage_name
    base = Path(calc.base)
    refused = cannot_be_named(calc, stage, from_attempt, cold)
    if refused:
        return None, refused
    if cold:
        return None, None
    if from_attempt:
        # A RUN NAMED is taken as said -- what it was is reported and
        # recorded; its stage, the one its folder lies in (`calcdirs.where`).
        attempt = base / from_attempt
        named = stage_name(where(attempt).stage)
        concluded, state, converged, detail = read_run(calc, named, attempt)
        return Continuation(stage=named, source=str(Path(from_attempt)),
                            by_default=False, concluded=concluded, state=state,
                            converged=converged, detail=detail), None
    try:
        prev = source_stage(calc, stage)
        if prev is None:
            return None, None
        return _by_default(calc, stage, prev)
    except unreadable() as exc:
        # RAISES NOTHING THE PERSON CAN FIX, as this module promises: for
        # a stage not prepared, a template prep would refuse is a refusal
        # here too, said.  A `TypeError` is a bug, and looks like one.
        return None, (f"what `{stage}` continues from cannot be read: "
                      f"{exc}")


def unreadable() -> tuple:
    """What a description, its template or a run's records raise when they
    do not read -- the person's to fix, said as a refusal."""
    from ..resolve import ResolveError
    from .errors import PrepError
    return (ValueError, KeyError, OSError, ResolveError, PrepError)


def cannot_be_named(calc, stage: str, from_attempt, cold: bool
                    ) -> Optional[str]:
    """Why ``--from`` / ``--cold`` cannot be taken here -- said before
    anything is written -- or ``None``.  Every door that takes them asks
    through this, with the calculation whole: whether a linked stage
    continues from another is the one door's (:func:`source_stage`)."""
    if not (from_attempt or cold):
        return None
    base, task = Path(calc.base), calc.task
    if from_attempt and cold:
        return ("--from and --cold are two answers to one question -- name "
                "the run it continues from, or start it from the "
                "calculation's structure.")
    from pathlib import PurePosixPath
    from ..identity import stage_name
    if inputs_of(task) is not None:
        # A LINKED RUNG'S INPUTS ARE ITS KIND'S: gathered from the rungs
        # upstream (the gather its pair names), never named.
        from ..kind_table import kind
        return (f"--from / --cold name what a stage continues from; "
                f"{kind(task.calculation).with_article}'s stage takes its "
                f"inputs from the stages upstream, gathered by its kind at "
                f"its first launch, and anew with --gather when it is "
                f"launched again.")
    if not independent(task):
        # A LINKED STAGE THAT CONTINUES FROM NONE -- a vibration's first
        # stage, a PySCF vibration's -- builds on the calculation's
        # structure: a run of another stage is not its input (a `freq`
        # run's `.XV` is a displaced geometry), and a first launch has
        # nothing to start cold from (`--cold` is a launch again's).  A
        # displacement sweep's later stage continues from its first
        # (`engines/vibration.md` § 5.9), and takes them as an independent
        # stage does -- by the one door (:func:`source_stage`).
        try:
            continues = source_stage(calc, stage)
        except unreadable() as exc:
            return f"what `{stage}` continues from cannot be read: {exc}"
        if continues is None:
            return (f"{'--from ' + repr(from_attempt) if from_attempt else '--cold'}"
                    f": `{stage}` builds on the calculation's structure -- "
                    f"no run of another stage is its input, and its first "
                    f"launch takes nothing to start cold from.")
    if from_attempt:
        p = PurePosixPath(str(from_attempt))
        if p.is_absolute() or ".." in p.parts:
            return (f"--from names a run of this calculation, by its folder "
                    f"(01_coarse/run-0): {from_attempt!r}")
        if not (base / from_attempt).is_dir():
            return (f"--from {from_attempt!r}: no such attempt in this "
                    f"calculation.  Name an attempt directory that has "
                    f"already run, e.g. '01_coarse/run-0'.")
        # THE STAGE IT LIES IN, as its folder states its place
        # (`calcdirs.where`): none for a folder in no stage's, or one that
        # states no place.
        head = where(base / from_attempt).stage
        named = stage_name(head)
        if named not in {s.name for s in task.stages}:
            # A STAGE TAKEN OUT OF THE DESCRIPTION keeps its folder and runs,
            # and nothing continues from it (`project-layout.md` § 4.2).
            return ((f"--from {from_attempt!r}: a run of {named!r}, which "
                     f"the description no longer holds -- nothing "
                     f"continues from a stage removed; describe it again, "
                     f"or name a run of a stage it holds.")
                    if named and calc.job(named) is not None else
                    (f"--from {from_attempt!r}: not a run in a stage folder "
                     f"of this calculation -- name a run as "
                     f"<NN>_<stage>/run-<n>."))
        # A RUN THAT WAS NEVER LAUNCHED holds nothing to continue from -- and
        # one opened by a refused send is the very run this launch fills.
        from ..runrecord import LaunchRecordError, launch_record
        try:
            ran = launch_record(base / from_attempt) is not None
        except LaunchRecordError as exc:
            return f"--from {from_attempt!r}: {exc}"
        if not ran:
            return (f"--from {from_attempt!r}: that run was never launched "
                    f"-- name a run that has run, e.g. '01_coarse/run-0'.")
    return None


def _by_default(calc, stage: str, prev: str
                ) -> Tuple[Optional[Continuation], Optional[str]]:
    """The default for ``stage``, which continues from ``prev``, the stage
    before it: the newest attempt, or the refusal (`continuation_answer`)."""
    from .materialize import latest_attempt
    base, task = Path(calc.base), calc.task
    # THE COMMANDS, from the one composer (`commands`): each names the
    # calculation and states the mode where its config sets none.  A choice
    # of run is said where it is taken, at the stage's launch
    # (`job-system.md` § 5.4).
    from ..identity import stage_key
    from ..runfiles import JOB_REQUEST_FILE
    from .commands import block, launch_lines, launch_pending, run_first
    from .group import members_of
    run_prev = block(run_first(prev, calc=calc))
    # EACH STAGE'S GROUP (`Calculation.group_of`): as prep formed it, or,
    # not prepared yet, the job request's, which its prep forms.
    job = calc.job(stage)
    g_prev, g_stage = calc.group_of(prev), calc.group_of(stage)
    together = (members_of(job) if job is not None
                else calc.request.members(g_stage)
                if calc.request is not None else [stage])
    # A CHOICE OF RUN A LAUNCH SAYS FOR ONE STAGE (`job-system.md` § 5.4):
    # a member of a group of several, whose first launch takes the group
    # whole, is offered it once it is a group of its own.
    mates = [n for n in together if stage_key(n) != stage_key(stage)]
    alone = not mates

    def _taking(*typed) -> List[str]:
        return launch_lines(TASK, stage, base=base, typed=typed)
    # THE WAY OUT THAT WORKS HERE.
    clean = (f"or start `{stage}` from the calculation's structure --\n"
             + block(_taking(("--cold", True))) + "\n" if alone else
             f"or choose what `{stage}` starts from -- an earlier run of "
             f"`{prev}` (--from) or the calculation's structure (--cold): a "
             f"launch says that for one stage, and `{stage}` is in group "
             f"{g_stage} with {', '.join(f'`{m}`' for m in mates)}, so give "
             f"it a group of its own first (Task setup, or {JOB_REQUEST_FILE}) "
             f"and prepare that group\n")
    if not task.holds(prev):
        # A STAGE THE DESCRIPTION NO LONGER HOLDS is continued from by
        # nothing (`project-layout.md` § 4.2): its prep, which resolves what
        # it continues from now (`commands.prep_of`) -- or a start from the
        # structure.
        from .commands import command, prep_of
        return None, (f"`{stage}` was prepared to continue from `{prev}`, "
                      f"which the description no longer holds -- nothing "
                      f"continues from a stage removed.  Prepare it again, "
                      f"which takes what it continues from now --\n"
                      + block(prep_of([stage], calc=calc)
                              or [command("prep", TASK, base=base)])
                      + "\n" + clean)
    relation = _relation(task, stage, prev)
    lead = f"`{stage}` continues from {relation}, `{prev}`"
    # THE STAGE BEFORE'S FOLDER, from the one door.
    container = calc.home(prev).dir

    attempt = latest_attempt(container)
    if attempt is None:
        return None, (f"{lead}, which has not run yet.  Run it "
                      f"first --\n{run_prev}\n{clean}")
    from ..parse.dirs.job import COMPLETE, completeness_of
    source = str(RunRef.at(base, attempt))
    concluded, state, converged, detail = read_run(calc, prev, attempt)
    if completeness_of(state) == COMPLETE:
        return Continuation(stage=prev, source=source, by_default=True,
                            concluded=concluded, state=state,
                            converged=converged, relation=relation,
                            detail=detail), None

    # REFUSED -- worded by what the run's state says, with a command for
    # each way on (§ 5.3: what molbuilder prints, you can type): prep's run
    # not launched goes with its group; a run a refused send opened, and
    # one launched, with the stage alone again (D4).
    what = f"the newest attempt of `{prev}`, {source},"
    launch_prev = block(launch_pending(prev, g_prev, attempt, base=base)
                        if state == "pending"
                        else launch_lines(TASK, prev, base=base))
    why, first = state_remedy(concluded, state, launch_prev,
                              detail=detail)
    # AN EARLIER RUN THAT CAN STAND IN WHEN ASKED FOR: the newest one to
    # build on, typed out -- never a placeholder.  Its ending is the
    # question, not its relaxation.
    other = (earlier_run(base, container, attempt, lambda a: completeness_of(
                 read_run(calc, prev, a).state) == COMPLETE)
             if alone else None)
    alt = (f"or continue from an earlier run of `{prev}` that finished --\n"
           + block(_taking(("--from", other))) + "\n"
           if other else "")
    return None, (f"`{stage}` continues from {what} {why}.  {first}\n"
                  f"{alt}{clean}")


def earlier_run(base, home, current, holds) -> Optional[str]:
    """THE NEWEST EARLIER RUN OF A STAGE THAT CAN STAND IN WHEN ASKED FOR
    -- of the runs in ``home``, the stage's folder, the newest but
    ``current`` that ``holds`` answers true for, by its address from the
    calculation's folder ``base``: what a refusal names with ``--from``;
    ``None`` for none."""
    from ..paths import attempt_dir, attempts_in
    for n in reversed(attempts_in(home)):
        a = attempt_dir(home, n)
        if a != Path(current) and holds(a):
            return str(RunRef.at(base, a))
    return None


#: A STAGE'S OWN NEWEST LAUNCHED RUN, as every sentence of a launch again
#: names it (`job-system.md` § 5.4).
OWN_LATEST = "its own latest run"


def _own_said(ran, base) -> str:
    """*its own latest run, 01_coarse/run-1* -- the run a launch again
    continues from, named from the calculation's folder."""
    return f"{OWN_LATEST}, {RunRef.at(base, ran)}"


def _stage_said(task, stage: str, prev: str) -> str:
    """*the stage before it, coarse* -- the stage ``stage`` continues from,
    with where it stands (:func:`_relation`); a relation that is its name
    already, said once: *stage `coarse`*."""
    relation = _relation(task, stage, prev)
    return relation if relation == _by_name(prev) else f"{relation}, {prev}"


def _by_name(prev: str) -> str:
    """The relation of a stage that is neither the one before nor the
    first: *stage `coarse`*."""
    return f"stage `{prev}`"


def _relation(task, stage: str, prev: str) -> str:
    """Where ``prev``, the stage ``stage`` continues from, stands in the
    ladder, in words: *the stage before it*, *the first stage* (a sweep's
    later stage's), or by its name (:func:`_by_name`)."""
    order = [s.name for s in task.stages]
    if prev in order and stage in order:
        if order.index(prev) == order.index(stage) - 1:
            return "the stage before it"
        if order.index(prev) == 0:
            return "the first stage"
    return _by_name(prev)


def continues_said(task, stage: str, *, template_text=None,
                   calc=None) -> List[str]:
    """WHAT ``stage`` CONTINUES FROM, a sentence each -- Task setup's
    *Continues from* column (`web/task-setup.md` § 5; `job-system.md` § 5.4):
    its relation as ``task``, the records as edited, says it -- a rung that
    takes inputs, what it takes from each rung (`ladder.inputs_of`); else the
    stage `ladder.stage_before` names (:func:`_relation`), or no run
    (`runrecord.no_run_said`); then, in ``calc`` -- the calculation the
    folder holds, ``None`` for none -- a launched stage what a launch again
    continues from, :func:`relaunch`'s answer: its own latest run -- a run
    of points, every point done there taken over -- or no run; where it
    has ended and left nothing to go on from (:func:`left_nothing`), the
    sentence `status` says (:func:`relaunch_said`, asked with the state
    :func:`relaunch` read); a job an older molbuilder prepared, its one
    sentence (`calculation.Calculation.older_prep`), as `status` says it.
    What its prep recorded is the Prep card's to compare (`prepared_with`),
    never this column's.  Raises what the records' readers raise mid-edit."""
    from ..runrecord import no_run_said, took_over_said
    from .commands import every_done_in, resumed_from_it
    from .ladder import inputs_by_upstream, stage_before
    from .materialize import launched_run
    by = inputs_by_upstream(task, stage)
    prev = None if by else stage_before(task, stage, template_text)
    out = ([f"takes {', '.join(fns)} from {up}" for up, fns in by.items()]
           or [no_run_said(False) if prev is None
               else _stage_said(task, stage, prev)])
    job = calc.job(stage) if calc is not None else None
    ran = launched_run(calc, job) if job is not None else None
    older = calc.older_prep(stage) if ran is not None else None
    if older is not None:
        # A JOB AN OLDER MOLBUILDER PREPARED: its launch again is refused,
        # its group prepared again -- the sentence the Prep card's next
        # step says (`job-contracts.md` § 6.1b, *Refused at acting*).
        out.append(older)
    elif ran is not None:
        again = relaunch(calc, job, ran=ran)
        # IT HAS ENDED AND LEFT NOTHING TO GO ON FROM: the sentence `status`
        # and prep say (:func:`relaunch_said`, `job-system.md` § 5.4).
        nothing = (again is not None
                   and ended_with_nothing(calc, stage, ran, state=again.state))
        out.append("launched again: " + (
            relaunch_said(calc, stage, ran, nothing=True) if nothing
            else no_run_said(bool(by)) if again is None
            else took_over_said([every_done_in(again.unit,
                                          _own_said(ran, calc.base))])
            + (f"; {resumed_from_it(again.resumes)}" if again.resumes
               else "")
            if again.unit is not None
            else _own_said(ran, calc.base)))
    return out


def carried_points(calc, stage: str, cont: Continuation) -> list:
    """THE POINTS ``stage`` TAKES OVER FROM THE RUN IT CONTINUES FROM --
    ``cont``, a run of another stage: each point there its declaration
    carries (`points.PointsOf.carried`), among ``stage``'s own prepared
    ones (`points.carried_of`), that is DONE by the one done door,
    with its folder, ``[(folder, point)]`` in the listing order -- what a
    displacement sweep's later stage measures at (`engines/vibration.md`
    § 5.9), and the force constants a *Refine Raman* stage plans its own
    optical calls on (`engines/vibration-raman.md` § 3) -- never what a planner
    planned there.  ``[]`` for a kind whose run carries no point."""
    from .points import points_of
    base, task = Path(calc.base), calc.task
    from .points import carried_of
    declared = points_of(task)
    run = base / cont.source
    if declared is None or not run.is_dir():
        return []
    wanted = {pt.rel for pt in carried_of(calc, stage)}
    names = calc.home(cont.stage).names
    return [(pdir, pt)
            for pdir, pt in declared.points_in(calc, cont.stage, run)
            if pt.rel in wanted
            and point_done(calc, cont.stage, run, pdir, pt, names)[0]]


def relaunch(calc, job, *, ran, cold: bool = False
             ) -> Optional[Continuation]:
    """What ``job``'s stage, LAUNCHED AGAIN, continues from -- the door
    `launch` asks, as a first launch asks :func:`continuation_answer`
    (`job-system.md` § 5.4, *A stage launched again*).  Any stage is
    launched again, however its last run ended: warm, from its OWN latest
    run -- ``ran``, its newest attempt launched, as launch found it -- when
    its kind resumes and it takes something from a run
    (`Job.relaunch_continues`); and a run of points always, said as what
    its walk takes over from that run, in its kind's unit (``unit``) --
    its launch records the run only where it takes something
    (`runs-of-points.md` § 3, *Plan the walk (2), in full*:
    `submit._launch_again`'s own rule); cold (``cold``), or a stage that
    takes nothing, continues from nothing: ``None``.  How that run ended is
    read in the run door's order (:func:`read_run`) and said, never judged.
    ``calc`` is the calculation as the launch opened it (A16)."""
    from ..kind_table import run_of_points
    from .points import rung_points_of
    base = Path(calc.base)
    stage = job.name
    points = bool(rung_points_of(calc, stage))
    if cold or not (job.relaunch_continues or points):
        return None
    concluded, state, converged, detail = read_run(calc, stage, ran)
    unit = (run_of_points(str(calc.task.calculation),
                          str(calc.task.engine)).unit if points else None)
    return Continuation(stage=stage, source=str(RunRef.at(base, ran)),
                        by_default=True, concluded=concluded, state=state,
                        converged=converged, detail=detail, points=points,
                        own=True,
                        unit=unit,
                        resumes=resumed_in(calc, stage, ran) if points
                        else ())


def continues_at(calc, stage: str, point, folder):
    """WHERE ``point``, CONTINUED FROM ITS OWN LAST RUN, GOES ON -- its
    folder there ``folder`` -- by its kind's declaration
    (`points.PointsOf.continues_at`, `runs-of-points.md` § 2.2): a
    `points.ContinuesAt`, or ``None`` where its handed files carry it on
    alone."""
    from .points import points_of
    declared = points_of(calc.task)
    return (declared.continues_at(calc, stage, point, Path(folder))
            if declared is not None else None)


def warm_files_in(job, folder) -> List[str]:
    """The warm files of ``job``'s own (`model.warm_carry` of the job from
    itself) that ``folder`` holds -- a point's folder in its last run: what
    its walk would hand it, before its kind is asked whether it goes on from
    them (:func:`warm_left`); none where it never began there."""
    from .model import warm_carry
    return [f for f in warm_carry(job, job) if (Path(folder) / f).is_file()]


def warm_left(calc, stage: str, job, point, folder) -> List[str]:
    """THE WARM FILES A POINT CONTINUED FROM ITS OWN LAST RUN TAKES -- each
    of ``job``'s own (`model.warm_carry` of the job from itself) that its
    ``folder`` in that run holds, where its kind says it goes on from them
    (:func:`continues_at`): none for a stage set ``restart: clean``, a
    folder its run left nothing in, or a point that cannot go on from what
    it left (`runs-of-points.md` § 1.2, § 3: a run continues from another
    only where it takes something from it).  The one question the walk that
    hands them over (`submit._points_walk`) and whether a launch again takes
    nothing (:func:`left_nothing`) ask; the words that say it will
    (:func:`resumed_in`) ask its two parts, the files and the kind's
    answer, as they say each."""
    files = warm_files_in(job, folder)
    if not files:
        return []
    at = continues_at(calc, stage, point, folder)
    return [] if at is not None and at.starts_over else files


def resumed_in(calc, stage: str, ran) -> Tuple[Tuple[str, object], ...]:
    """THE CALLS A LAUNCH AGAIN CONTINUES, OR STARTS OVER -- of ``stage``'s
    run ``ran``, each its kind continues (its relaunch *continue*,
    `runs-of-points.md` § 1.2: a SIESTA vibration's relaxation and force
    constants, `engines/vibration-siesta-run.md` § 6), not done there by the
    one done door, whose folder there holds files its walk would hand it:
    ``(its words, where it goes on)`` -- the declaration's answer
    (:func:`continues_at`), ``None`` for a call its files carry on alone, a
    `points.ContinuesAt` saying how far it got, or that it starts over and why.
    A call that never began says nothing.  ``()`` for a kind whose points start
    over, or none left to continue."""
    from ..runpoints import CONTINUE
    from .points import points_of
    declared = points_of(calc.task)
    if declared is None or ran is None:
        return ()
    job = calc.job(stage)
    names = calc.home(stage).names
    return tuple((pt.words(), continues_at(calc, stage, pt, pdir))
                 for pdir, pt in declared.points_in(calc, stage, Path(ran))
                 if declared.relaunch_of(pt) == CONTINUE
                 and warm_files_in(job, pdir)
                 and not point_done(calc, stage, Path(ran), pdir, pt,
                                    names)[0])


def left_nothing(calc, stage: str, ran) -> bool:
    """WHETHER ``stage``'s RUN ``ran`` -- its newest launched run -- LEFT
    NOTHING TO GO ON FROM: a launch again takes nothing from it
    (`job-system.md` § 5.4, the one definition) -- a run of one, none of
    the files it continues from, by the check the launch's opener asks
    (`materialize.continuation_files`); a run of points, no point done there
    by the one done door, and no point not done that goes on from what it
    left (:func:`warm_left`).  Such a run starts from the beginning, and the
    launch records no run it continued from.  Asked of a run that has
    ended (:func:`ended_with_nothing`), by the sentence `status`, prep's
    preview and Task setup's *Continues from* say (:func:`relaunch_said`),
    and by launch's launch again of a run of one (`submit._launch_again`);
    a run of points' walk answers it from what it takes as it plans
    (`submit._points_walk`), by the same two questions, and hands that to
    :func:`ended_with_nothing`."""
    from ..runpoints import CONTINUE
    from .materialize import continuation_files
    from .points import points_of, rung_points_of
    job = calc.job(stage)
    if ran is None or job is None:
        return False
    if not rung_points_of(calc, stage):
        if not job.relaunch_continues:
            return False
        try:
            continuation_files(calc, stage, str(RunRef.at(calc.base, ran)),
                               named=False)
        except ValueError:
            return True
        return False
    declared = points_of(calc.task)
    if declared is None:
        return False
    names = calc.home(stage).names
    held = list(declared.points_in(calc, stage, Path(ran)))
    return (not any(point_done(calc, stage, Path(ran), pdir, pt, names)[0]
                    for pdir, pt in held)
            and not any(warm_left(calc, stage, job, pt, pdir)
                        for pdir, pt in held
                        if declared.relaunch_of(pt) == CONTINUE))


def ended_with_nothing(calc, stage: str, ran, *,
                       state: Optional[str] = None,
                       took_nothing: Optional[bool] = None) -> bool:
    """WHETHER ``stage``'s RUN ``ran`` HAS ENDED AND LEFT NOTHING TO GO ON
    FROM (:func:`left_nothing`) -- its state asked first: a run still going
    has not left what it will leave, and is said in its kind's words
    (`job-system.md` § 5.4).  ``state`` is ``ran``'s state where the caller
    read it already, else read here by the one door whichever kind
    (:func:`read_run`); what it left is asked only of a run that has ended
    -- ``took_nothing`` where the caller planned the launch again already:
    whether it takes nothing from ``ran``, the one definition, which a run
    of points' walk answers as it plans (`submit._points_walk`).  Asked by
    :func:`relaunch_said`, by Task setup's *Continues from*
    (:func:`continues_said`), which says that run's sentence alone, and by
    launch's launch again (`submit._launch_again`, `_points_walk`)."""
    from ..parse.dirs.job import FINAL_STATES
    if ran is None or took_nothing is False:
        return False
    if state is None:
        state = read_run(calc, stage, Path(ran)).state
    if state not in FINAL_STATES:
        return False
    return (took_nothing if took_nothing is not None
            else left_nothing(calc, stage, ran))


def relaunch_said(calc, stage: str, ran, *, state: Optional[str] = None,
                  nothing: Optional[bool] = None) -> str:
    """WHAT ``stage``'s NEXT LAUNCH TAKES, launched again from ``ran`` -- its
    newest launched run -- in the one sentence prep's preview of a launched
    stage and `status`'s failed group say it in (`commands.relaunch_words`),
    and Task setup's *Continues from* where that run left nothing
    (:func:`continues_said`): where ``ran`` has ended and left nothing to go
    on from (:func:`ended_with_nothing`; ``nothing`` where the caller asked
    it already, ``state`` its state where the caller read it), that it
    starts from the beginning.  Its facts asked here, for each: whether it
    is a run of points (`points.rung_points_of`), whether it continues
    (`Job.relaunch_continues`), the calls its walk continues or starts over
    (:func:`resumed_in`), and whether it left nothing."""
    from .commands import relaunch_words
    from .points import rung_points_of
    points = bool(rung_points_of(calc, stage))
    if nothing is None:
        nothing = ended_with_nothing(calc, stage, ran, state=state)
    return relaunch_words(
        calc.task, points=points,
        continues=calc.job(stage).relaunch_continues,
        resumes=resumed_in(calc, stage, ran) if points else (),
        left_nothing_in=(str(RunRef.at(calc.base, ran)) if nothing else None))


def state_remedy(concluded: Optional[str], state: Optional[str],
                 launch_block: str, *,
                 detail: Optional[str] = None) -> Tuple[str, str]:
    """``(why, what to do first)`` for a run a stage would build on and may
    not: worded by what the run's state says, the way on a command you can
    type (`job-system.md` § 5.3) -- the hand-over's default and a transport
    rung's gather say it alike.  A run that ended with an error, or stopped,
    is LAUNCHED again, never prepared again (`job-system.md` § 5.0, § 5.4)."""
    again = f"Launch it again --\n{launch_block}"
    # A RECORD THAT DOES NOT READ is said as its reader says it -- the file
    # named, and what cannot be told from it -- never read as an ending.
    # Its words come last, in the place of what to do first.
    if state == "unreadable":
        return "whose records do not read", detail
    # FAILED, IN THE STATUS DOOR'S WORDS -- why, as `status` says it: a
    # run that exited 0 while its output says the engine stopped is one
    # (its completeness *partial, final*)
    if concluded is not None or state == "failed":
        return (f"which failed -- {detail or f'concluded ({concluded})'}",
                again)
    if state == "pending":
        return "which has not been launched", f"Launch it --\n{launch_block}"
    from ..parse.dirs.job import LIVE_STATES
    if state in LIVE_STATES:
        return f"which is {state}", "Let it finish"
    return ("which stopped without its conclusion marker -- killed, or out "
            "of time", again)


def continue_from_choices(calc, stage: str) -> Optional[dict]:
    """What Task setup's **Continue from** offers ``stage`` -- the launch's
    own answer (`web/task-setup.md` § 11; `job-system.md` § 5.4), served
    before it acts: before its first launch, `ready.first_launch_takes` --
    the run it continues from by default and what it would take, or, while
    the launch would refuse it, the refusal whole; once it has run,
    :func:`relaunch` -- its own latest run, the default of a launch again,
    or, for a kind that does not resume, no run.  ``by_default`` names that
    default in words.  Beside it, each LAUNCHED run of the stage it
    continues from, with what it was (`materialize.newest_launched`: a run
    never launched is no choice) and what a launch naming it would take --
    the launch's own answer for ``--from`` (``line``), or its refusal
    (``refused``); and ``cold``, the calculation's structure, ``--cold``, a
    choice for every stage that continues -- each said by the server.  ``None`` when it continues from no stage's run
    (:func:`source_stage`)."""
    from ..paths import attempt_dir as _adir
    from ..paths import attempt_index, attempts_in
    from ..runrecord import no_run_said
    from .materialize import launched_run, newest_launched
    from .ready import first_launch_takes
    base = Path(calc.base)
    prev = source_stage(calc, stage)
    if prev is None:
        return None
    job = calc.job(stage)
    ran = launched_run(calc, job) if job is not None else None
    if ran is not None:
        got, refused = relaunch(calc, job, ran=ran), None
        by_default = (_own_said(ran, base) if got is not None
                      else no_run_said(False))
    else:
        got, _gather, refused = first_launch_takes(calc, stage)
        by_default = (f"{_stage_said(calc.task, stage, prev)} -- its "
                      f"newest run")
    default = (dict(got.as_dict(),
                    line=got.line(got.carries or (), would=True))
               if got is not None
               else {"line": f"{CONTINUES_FROM} {no_run_said(False)}"}
               if refused is None else None)
    # THE RUNS IT MAY BE STARTED FROM, each launched: none of a stage the
    # description no longer holds -- nothing continues from a stage removed
    # (`project-layout.md` § 4.2), and the refusal above says so with its
    # way on.
    container = calc.home(prev).dir if calc.task.holds(prev) else None
    newest = newest_launched(container) if container else None
    runs = []
    for n in (reversed(attempts_in(container)) if newest is not None else ()):
        if n > attempt_index(newest.name):
            continue
        a = _adir(container, n)
        source = str(RunRef.at(base, a))
        c, st, _v, d = read_run(calc, prev, a)
        named, _gather, why = first_launch_takes(calc, stage,
                                                 from_attempt=source)
        runs.append({"source": source, "what": _what_it_is(c, st, d),
                     **({"line": named.line(named.carries or (),
                                            would=True)}
                        if named is not None else {"refused": why})})
    # THE CALCULATION'S STRUCTURE, ``--cold``: no run, in the one
    # composer's words (`runrecord.no_run_said`) -- a stage that continues
    # from another's run gathers nothing (a transport rung continues from
    # none, :func:`source_stage`).
    none = no_run_said(False)
    return {"from_stage": prev, "by_default": by_default,
            "default": default, "refused": refused, "runs": runs,
            "cold": {"said": none, "line": f"{CONTINUES_FROM} {none}"}}


def point_done(calc, stage: str, run, pdir, pt, names, *, st=None
               ) -> Tuple[bool, str]:
    """Whether the point ``pt`` of a run of points of ``calc``, in ``pdir``
    below ``run``, is DONE -- the done door (:func:`done`) asked with its
    kind's declaration (`points.PointsOf`): what the point must hold, whether
    its verdict counts (`execution/runs-of-points.md` § 4.2).  The one
    question status (:func:`point_rows`), launch's walk, a reuse of a
    finished calculation and what a launch again takes (:func:`resumed_in`,
    :func:`left_nothing`) ask of a point; ``st`` the point's state
    where the caller read it already."""
    from ..deck_record import DeckRecordUnreadable
    from .points import points_of
    declared = points_of(calc.task)
    try:
        must_hold, unread = declared.must_hold(calc, stage, pt, pdir), None
    except DeckRecordUnreadable as exc:
        must_hold, unread = (), str(exc)
    ok, why = done(pdir, names, base=calc.base, launched_in=run,
                   must_hold=must_hold,
                   verdict_counts=declared.verdict_counts(pt), st=st)
    if ok and unread is not None:
        # A RECORD THE POINT IS JUDGED BY THAT DOES NOT READ -- its deck's
        # record of what it shares, say: a point its run would call done is
        # not done, in that reader's words; one failed or still running
        # keeps its run's own (`runs-of-points.md` § 4.2) -- never the
        # whole status refused.
        return False, unread
    return ok, why


def point_rows(calc, stage: str, run, names, *, index=None,
               shown: bool = False):
    """A SWEPT RUN'S POINTS AS `status` READS THEM -- `StageStatus.points`'
    rows for ``run``, a run of ``calc``, the calculation whole: the folder
    each ran in, whether it is done, where it came from -- taken over (the
    run's index, ``taken_from``), the point of its run it started from, or
    the point of its own last run it is continued from (its
    `.continued-from`), each said by the one composer
    (`runrecord.point_source`: ``came_from``) -- what it is a copy of, a
    point of a run copied in whole (`runrecord.copied_of`,
    `engines/transport-reuse.md`), and what it alone took (its
    `.gathered-from`, beyond the run's own gather).  The one per-point reader
    (`engines/transport.md` § 2a.11): the status door asks it for a stage's
    latest run, the record for the run a transmission gathered
    (`engines/transport-results.md`), so the two never read a point two ways.
    Each row in the job's own shape too (`runpoints.rows_of`,
    `execution/runs-of-points.md` § 4.7): ``rel``, ``words``, ``phase``,
    ``round``, ``needs`` -- launch's, from the run's index (``index``, read
    here when not handed in) -- ``ended`` and ``ran``, so one rule answers both
    sides.  WHAT THE JOB DECIDED of a point is the index's alone
    (`runs-of-points.md` § 1.2, *The kind's pick*, rule 9): a point its pick
    left out reads *left out*, the kind's reason its why; where the pick
    failed, the job's ``not_run`` reason is a point's why (*the pick failed:
    …*, rule 8); its ``picked`` stamp rides its row -- its turn is composed by
    :func:`points_state`, never the job's last.  ``shown``, a view's
    (:func:`points_shown`): each point's state is its index entry's, by the
    job's one rule (`runpoints.rows_of`), its folder not opened -- but the
    point started and not ended, and the first one that ran short of done,
    each read whole -- and where such a point started from is said only
    where the index has it.  Returns ``(rows, running)``, the second whether
    any point not done is running."""
    from ..parse.dirs.job import FINAL_STATES
    from ..runpoints import (LEFT_OUT, PICK_FAILED, entry_of, index_at,
                             rows_of, taken_over_failed)
    from ..runs import concluded
    from ..runrecord import (RunRef, copied_of, point_source,
                             read_continued_from)
    from .points import points_of
    base, task = Path(calc.base), calc.task
    declared = points_of(task)
    gathered = gathered_lines(run)
    if index is None:
        index = index_at(run, names) or {}
    pick_failed = (index.get("pick_ended") or {}).get("how") == PICK_FAILED
    told = rows_of(index, run) if shown else []
    short = next((r["rel"] for r in told if not r["done"]
                  and r["state"] in ("finished", "failed")), None)
    told = {r["rel"]: r for r in told if r["rel"] != short
            and (r["ended"] or not r["started"])}
    pts, running = [], False
    for pdir, pt in declared.points_in(calc, stage, run):
        # ITS RUN'S STATE AND VERDICT, through the one door every reader of
        # a run's state asks (`runs.concluded`: the run's record, and its
        # job where this machine holds it, the answer written once) --
        # whether it is done read from the same state; a point done
        # finished; decided on these, never on the reason's words.
        opened = pdir.is_dir()
        if pt.rel in told:
            pts.append(_row_as_told(base, run, pdir, pt, told[pt.rel],
                                    entry_of(index, pt.rel), opened))
            continue
        st = (concluded(pdir, names, base=base, launched_in=run)
              if opened else None)
        ok, why = point_done(calc, stage, run, pdir, pt, names, st=st)
        state = ("finished" if ok else st.state if st is not None
                 else "pending")
        entry = entry_of(index, pt.rel) or {}
        failed = taken_over_failed(entry)
        if failed:
            # A POINT TAKEN OVER WHOSE KIND'S STEP, run on it again here,
            # failed: failed, by the job's own rule.
            ok, state, why = False, "failed", failed
        if state == "failed" and not st.started:
            # A POINT ITS WALK NEVER BEGAN -- no start of its own in its
            # folder, no session log -- whatever its run's job came to (a
            # scheduler's stop read as the point's end): it waits in the
            # walk, and once the walk is over it is *not run*, never failed
            # (:func:`never_reached`, `execution/runs-of-points.md` § 1.3).
            state = "queued"
        if entry.get("left_out") is not None and not ok:
            # LEFT OUT by the job's pick (§ 1.2, *The kind's pick*, rule 5):
            # ended, never done, never short of done -- the kind's reason
            # beside it (§ 1.3).
            state, why = LEFT_OUT, entry["left_out"]
        running = running or state == "running"
        unread = None
        try:
            src = read_continued_from(pdir) if pdir.is_dir() else None
        except LaunchRecordError as exc:
            # A RECORD THAT DOES NOT READ is said on its point's row, in
            # its reader's words -- never read as a start, and never the
            # whole status.
            src, unread = None, str(exc)
        try:
            copied = copied_of(base, pdir) if opened else None
        except LaunchRecordError as exc:
            copied, unread = None, str(exc)
        took = [g for g in gathered_lines(pdir) if g not in gathered]
        # WHERE IT CAME FROM, by the one composer: taken over, started
        # from a point of this run, or continued from its own last run's.
        came = point_source(RunRef.at(base, pdir), src,
                            entry.get("taken_from"))
        pts.append(_row(
            run, pt, entry, state=state, done=ok, why=why,
            ended=state in FINAL_STATES, ran=state == "finished",
            # ITS RUN'S STATE IN THE STATUS DOOR'S WORDS.
            detail=st.detail if st is not None else None,
            # THE JOB'S OWN REASON where its pick failed (rule 8): what
            # `never_reached` says it by.
            not_run=entry.get("not_run") if pick_failed else None,
            opened=opened, verdict=st.verdict if st is not None else None,
            # WHETHER ITS RUN HOLDS AN ENGINE OUTPUT -- one that speaks
            # (`run_status`'s active source): what a view's point at work is
            # chosen by (`architecture.md` § 3.2).
            output=st is not None and st.active_source is not None,
            came=_came(came, own=bool(gathered)
                       if opened and unread is None else None),
            copied=copied, unread=unread, took=took))
    return pts, running


def _row(run, pt, entry, *, state, done, why, ended, ran, detail, not_run,
         opened, verdict, output, came, copied, unread, took) -> dict:
    """ONE POINT'S ROW, whoever judged it -- its folder's reading
    (:func:`point_rows`) or its run's index (:func:`_row_as_told`): the one
    place a row's keys are written.  ``entry`` its index entry, ``verdict``
    its run's ``(of, converged)`` and ``came`` where it came from
    (:func:`_came`)."""
    from ..parse.engines._run_ending import verdict_words
    return {**pt.to_wire(),
            # THE POINT IN ITS ONE WIRE FORM, whole -- what a view names a
            # row's point by (`runstatus.points_view`).
            "wire": pt.to_wire(),
            # THE JOB'S SHAPE (`runpoints.rows_of`): which point, its words,
            # phase, round and needs as launch listed it.
            "rel": pt.rel, "words": pt.words(), "point": pt.words(),
            "phase": entry.get("phase"), "round": entry.get("round"),
            "needs": list(entry.get("needs") or ()),
            "ended": ended, "ran": ran, "not_run": not_run,
            "picked": entry.get("picked"), "left_out": entry.get("left_out"),
            "folder": RunPlace.of(run).walked(pt.rel),
            "state": state, "done": done, "why": why, "detail": detail,
            "opened": opened, "output": output,
            # THE VERDICT IN ITS OWN WORDS -- `geometry NO` for a
            # relaxation, `SCF NO` for an SCF (`job-system.md`, rule 4).
            "converged": verdict[1] if verdict is not None else None,
            "verdict_words": verdict_words(verdict),
            # WHAT LAUNCH TOOK IT OVER FROM, its run's own index
            # (`runpoints.taken_from`).
            "taken_from": entry.get("taken_from") or None,
            **came, "start_unread": unread, "copied_from": copied,
            "took": took}


def _came(source, own: Optional[bool] = None) -> dict:
    """WHERE A POINT CAME FROM, as its row says it: ``source`` the one
    composer's answer (`runrecord.point_source`) -- or, with no record of
    one, what it began from, its run having gathered files or not
    (``own``, `runrecord.own_start_said`); ``None`` says nothing."""
    from ..runrecord import CONTINUED_FROM, STARTED_FROM, own_start_said
    relation, where_from = source if source else (None, None)
    return {"started_from": where_from if relation == STARTED_FROM else None,
            "continued_from": (where_from if relation == CONTINUED_FROM
                               else None),
            "came_from": (f"{relation} {where_from}" if source
                          else own_start_said(own) if own is not None
                          else None)}


def _row_as_told(base, run, pdir, pt, told, entry, opened: bool) -> dict:
    """A POINT'S ROW AS ITS RUN'S INDEX TELLS IT (:func:`point_rows`,
    ``shown``) -- ``told`` the job's judgement of it (`runpoints.rows_of`),
    ``entry`` its index entry.  A planned point started from the point that
    planned it; of any other walked here, :func:`with_starts` says what its
    own record does."""
    from ..parse.dirs.job import ENDED_WELL
    from ..runrecord import RunRef, copied_of, point_source
    of = entry.get("verdict")
    planner = entry.get("planned_by")
    source = (RunRef.at(base, RunPlace.of(run).point(planner))
              if planner and not entry.get("taken_from") else None)
    copied = unread = None
    if opened:
        try:
            copied = copied_of(base, pdir)
        except LaunchRecordError as exc:
            unread = str(exc)
    state = told["state"] if opened or told["ended"] else "pending"
    why = told["why"] or told["left_out"]
    return _row(
        run, pt, entry, state=state, done=told["done"],
        why="done" if told["done"] else why or state,
        ended=told["ended"], ran=told["ran"],
        detail=ENDED_WELL if told["ran"] else why, not_run=told["not_run"],
        opened=opened,
        verdict=(of["of"], bool(of["converged"])) if of else None,
        # A POINT THAT EXITED, whatever its exit, is taken to hold its
        # output: no folder is opened to ask.
        output=told["ran"] or told["exit"] is not None,
        came=_came(point_source(RunRef.at(base, pdir), source,
                                entry.get("taken_from"))),
        copied=copied, unread=unread, took=[])


def with_starts(calc, run, rows) -> list:
    """``rows`` of a run as it is shown (:func:`points_shown`), each point
    whose start its index does not hold given what its own record says --
    the sentence `status` says of one stage's points (`job-system.md`
    § 5.4): one small file read for each such point."""
    from ..runrecord import RunRef, point_source, read_continued_from
    base, place, out = Path(calc.base), RunPlace.of(run), []
    gathered = gathered_lines(run)
    for p in rows:
        if p["opened"] and not p["came_from"] and not p["start_unread"]:
            pdir = place.point(p["rel"])
            p = dict(p, took=[g for g in gathered_lines(pdir)
                              if g not in gathered])
            try:
                p.update(_came(point_source(RunRef.at(base, pdir),
                                            read_continued_from(pdir), None),
                               own=bool(gathered)))
            except LaunchRecordError as exc:
                p["start_unread"] = str(exc)
        out.append(p)
    return out


def points_verdict(pts, summary: str, *, record) -> "tuple[str, str]":
    """A run of points' state once nothing in it runs -- the job's own rule
    (`runpoints.run_state`, `execution/runs-of-points.md` § 4.4) over
    `status`'s rows: by its kind's ``finished`` (``record``, the kind
    table's), every point done or every point ran.  Its words after
    ``summary``, the count in the kind's words.  Asked by
    :func:`points_state`."""
    from ..runpoints import run_state
    state, why = run_state(pts, {"finished": record.finished,
                                 "unit": record.unit})
    return state, (f"{summary}; {why}" if why else summary)


def count_of(task, pts, index) -> str:
    """A RUN OF POINTS' COUNT in its kind's words -- the kind table's
    record's ``count`` part over `status`'s rows and the facts launch wrote
    into the run's index (``index``), the job's count's own words
    (`execution/runs-of-points.md` § 4.7)."""
    from .points import record_part
    return record_part(task, "count")(pts, index.get("facts") or {})


def taken_over(p) -> bool:
    """Whether a point was taken over from an earlier run -- its run's own
    index names the run that computed it (one hop, `engines/transport.md`
    § 2a.11; :func:`point_rows`' ``taken_from``), as launch decided it: a
    `relax` call continued warm from its own last run ran here, and is not
    (`engines/vibration-siesta-run.md` § 6)."""
    return bool(p.get("taken_from"))


def _walked_here(pts) -> list:
    """The points a run walks itself -- every point but those it took
    over from an earlier run (:func:`taken_over`) and those copies of the
    finished calculation's points (`engines/transport-reuse.md`): taken over
    from it, or a run copied in whole, which walks none."""
    return [p for p in pts if not (p["done"] and (taken_over(p)
                                                  or p.get("copied_from")))]


def gathered_lines(folder) -> List[str]:
    """Each entry of ``folder``'s ``.gathered-from`` said
    (`runrecord.read_gathered_from`, `runrecord.gathered_said`: ``T.DM from
    01_seed/run-0``), in the order taken; ``[]`` when there is none."""
    from ..runrecord import gathered_said, read_gathered_from
    try:
        return [gathered_said(fn, src)
                for src, fn in read_gathered_from(folder)]
    except LaunchRecordError as exc:
        # SAID ON ITS ROW, in its reader's words -- never the whole status.
        return [str(exc)]



def never_reached(pts) -> list:
    """``pts`` of a run of points that has ended, each point still pending
    or queued -- one its walk never ran -- *not run* (`runpoints.NOT_RUN`),
    never failed, its why the job's own
    (`runpoints.why_not_run`, `execution/runs-of-points.md` § 4.5): *it
    builds on <words>, which failed*, or `runpoints.NEVER_REACHED`."""
    from ..runpoints import NOT_RUN, why_not_run
    pts = list(pts)
    out = []
    for p in pts:
        if p["state"] in ("pending", "queued"):
            # THE JOB'S OWN REASON where it stamped one (*the pick failed:
            # …*), else the one rule's.
            why = p.get("not_run") or why_not_run(pts, p["rel"])
            p = dict(p, state=NOT_RUN, ended=True, ran=False, why=why,
                     not_run=why)
        out.append(p)
    return out


def points_state(calc, stage: str, run, names, *, launch,
                 shown: bool = False) -> "Tuple[str, str, list]":
    """A LAUNCHED RUN OF POINTS' STATE -- ``(state, detail, rows)``, the one
    rule the status door and the gather ask (`engines/transport.md`
    § 2a.11), of ``run``, a run of ``calc``, the calculation whole:
    ``running`` while a point runs, or while the run's end is not through --
    between two points, or a step after an engine at work: its index not
    closed, or its job still keeping its summary (`run_plugins.keeper`) --
    and a job launched from this machine that holds the run is going
    (`joblist.going_of`); ``queued`` while nothing the run walks itself has
    started (a run that walks none -- a run copied in whole -- is read by
    its points; one whose planner, taken over, is still to plan its points,
    while the job that holds it is going); else the points'
    verdict (:func:`points_verdict`) --
    ``finished``, or ``failed`` naming the first point not done, a chain
    that stopped among them: a point the ended walk never began is *not
    run* (:func:`never_reached`), no point queued.
    A run the job the reader runs inside sent (:func:`_own_job_s`) is read
    by its points alone: its walk has returned, and the job, the reader's
    own, is still going (`job-system.md` § 6.0, *A sequence of groups*).
    ``shown``: its rows as a view reads them (:func:`point_rows`)."""
    from ..joblist import going_of
    from ..run_plugins import keeper
    from ..runpoints import index_at, taken_over_unplanned
    from ..runs import ended_before_a_point
    from .points import points_of, record_of
    base, task = Path(calc.base), calc.task
    declared, record = points_of(task), record_of(task)
    index = index_at(run, names) or {}
    pts, running = point_rows(calc, stage, run, names, index=index,
                              shown=shown)
    pts = _with_turns(calc, run, pts, index, ended=False)
    summary = count_of(task, pts, index)
    if running:
        return "running", summary, pts
    # QUEUED, in its words: the job's id where a queue gave one.
    jid = (launch or {}).get("job_id")
    queued = (f"queued as job {jid}" if jid
              else "launched, nothing run yet")
    walked = _walked_here(pts)
    if walked and all(p["opened"] and p["state"] in ("pending", "queued")
                      for p in walked):
        # NOTHING THIS RUN WALKS HAS RUN YET -- the points it took over
        # from an earlier run are that run's, done before it was sent --
        # unless its job is over: cancelled in the queue, or a process
        # that died before its first point.
        own = _own_job_s(launch)
        if not own and not ended_before_a_point(base, run, names):
            return "queued", queued, pts
        pts = _with_turns(calc, run, never_reached(pts), index, ended=True)
        state, detail = points_verdict(pts, count_of(task, pts, index),
                                       record=record)
        return state, (detail + (" -- its walk ended before any point "
                                 "started" if own else
                                 " -- its job ended before any point "
                                 "started")), pts
    planners = [c.planner.rel for c in declared.containers(calc, stage)]
    closed = index.get("finish") is not None
    unplanned = not closed and taken_over_unplanned(index, planners)
    # THE RUN'S END IS THROUGH once its index is closed and its job has let
    # go of its summary, its plugins done (`monitor-plugins.md` § 6): a
    # result still being written is never read as the run's last.
    going = ((not closed or keeper(run) is not None)
             and not _own_job_s(launch)
             and going_of(base, run)[0] is True)
    if going and not (unplanned and all(p["done"] for p in pts)):
        return "running", summary + (
            " (its step after the engine at work)"
            if all(p["ended"] for p in pts)
            else " (between two points)"), pts
    # THE WALK HAS ENDED: a point it never began is *not run*.
    pts = _with_turns(calc, run, never_reached(pts), index, ended=True)
    summary = count_of(task, pts, index)
    state, detail = points_verdict(pts, summary, record=record)
    if state == "finished" and unplanned:
        # EVERY POINT TAKEN OVER, AND ITS PLANNER'S STEP STILL TO PLAN THE
        # REST (`runs-of-points.md` § 1.2, *A planner carried plans again*):
        # waiting while the job that holds the run is going, else short.
        if going:
            return "queued", queued, pts
        return "failed", (f"{detail}; it ended before its {record.unit}s "
                          f"were planned"), pts
    return state, detail, pts


def _with_turns(calc, run, pts, index, *, ended: bool) -> list:
    """EACH POINT'S TURN in what is to come (`execution/runs-of-points.md`
    § 1.2, *The kind's pick*, rule 4) -- composed here by the kind table's
    record's ``queue`` part (`points.record_part`), from the stage's files as
    they are now, with what the kind says beside each (a vibration: its
    mode's weight and where that comes from) -- for the stage's NEWEST
    LAUNCHED RUN alone: while its walk goes, as the walk will go on; once it
    has ended (``ended``), as a launch again would walk it, the points done
    taken over and none picked.  Any other run's rows, and a kind that does
    not pick, carry none: an older run reads as it ended."""
    from ..runpoints import with_queue
    from .materialize import newest_launched
    from .points import record_of, record_part
    record = record_of(calc.task)
    pts = [dict(p, turn=None) for p in pts]
    if record is None or record.queue is None:
        return pts
    stage_dir = RunPlace.of(run).stage_dir
    newest = newest_launched(stage_dir)
    if newest is None or Path(newest).resolve() != Path(run).resolve():
        return pts
    asked = ([dict(p, ended=bool(p["done"]), picked=None) for p in pts]
             if ended else pts)
    queue = record_part(calc.task, "queue")
    return with_queue(pts, queue(asked, (index or {}).get("facts"),
                                 stage_dir))


def _own_job_s(launch) -> bool:
    """Whether the job the reader runs inside (`joblist.inside_job`) sent
    the run whose launch record is ``launch`` -- its sequence by name, and
    its job by id where a queue gave one (run here, none: two going jobs of
    one name cannot be, their groups held): then its walk has returned
    before the reader reads it, and nothing asks the job, the reader's
    own."""
    from ..joblist import inside_job
    got = inside_job()
    if got is None or not isinstance(launch, dict):
        return False
    job, name = got
    return (launch.get("sequence") == name
            and launch.get("job_id") in (None, job))


#: A RUN A REFUSED SEND OPENED -- the newest folder of a stage launched
#: before, with no launch record: not a run yet (a refused launch records
#: nothing), and filled anew by the stage's next launch (`job-system.md`,
#: *The task*: a run's states).
REFUSED_OPEN = ("opened by a launch whose send was refused -- not launched; "
                "its next launch fills it anew")


def pending_words(run, detail: str = "prepared, not launched") -> str:
    """A run not launched, in words: prep's first run as ``detail`` says
    it; a later one, opened by a launch whose send was refused
    (`paths.opened_by_refused_send`)."""
    from ..paths import opened_by_refused_send
    return (REFUSED_OPEN if run is not None
            and opened_by_refused_send(run) else detail)


@dataclasses.dataclass(frozen=True)
class PointsReading:
    """ONE READING OF A RUN OF POINTS (`execution/architecture.md` § 3.2:
    *a run's points are read once per answer*) -- its state and its count
    in the kind's words, its points' rows (:func:`point_rows`), and the
    launch record it was read with."""
    state: str
    detail: str
    rows: Tuple[dict, ...] = ()
    launch: Optional[dict] = None

    def converged(self, task, stage: str) -> Optional[str]:
        """WHAT THE RUN SAYS IT CONVERGED, in the status column's words
        (`job-system.md`, rule 4) -- the one rule its row and what a stage
        continues from say alike (:func:`read_run`): the first point whose
        output says it did not, in that verdict's own words (a
        relaxation's ``geometry NO``, an SCF's ``SCF NO``); ``SCF yes``
        for a rung of ``task`` that computes an SCF -- ``stage``'s roles'
        fact in the kind table (``computes``; a transmission, a product of
        the device's, converges nothing) -- when every point's output says
        it converged; otherwise ``None``, nothing yet."""
        from ..identity import COMPUTES_SCF
        from ..kind_table import kind
        from ..template import stage_roles
        pts = self.rows
        no = next((p for p in pts if p["converged"] is False), None)
        if no is not None:
            return no["verdict_words"]
        k = kind(str(task.calculation))
        scf = any((r := k.role(name)) is not None
                  and r.computes == COMPUTES_SCF
                  for name in stage_roles(str(task.engine),
                                          str(task.calculation), stage)
                  or ())
        return ("SCF yes" if pts and scf
                and all(p["converged"] is True for p in pts) else None)


def points_shown(calc, stage: str, run, names=None) -> PointsReading:
    """THE RUN OF POINTS IN ``run`` AS A VIEW SHOWS IT
    (`execution/monitor-plugins.md` § 7) -- :func:`read_points`' answer, each
    point's state from the run's index and the folders of two points opened
    at most: what `status`, the ladder, the Results tab, Task setup and the
    Jobs tab ask.  What acts on a run asks :func:`read_points`.  A run copied
    in from a finished calculation holds that calculation's index, so it is
    shown from its points' own files."""
    from ..runrecord import copied_of
    try:
        copied = copied_of(calc.base, run)
    except LaunchRecordError:
        copied = True
    return read_points(calc, stage, run, names, shown=not copied)


def read_points(calc, stage: str, run, names=None, *,
                shown: bool = False) -> PointsReading:
    """THE RUN OF POINTS IN ``run``, a run of ``calc`` -- the calculation
    whole, as the verb opened it (A16) -- READ ONCE, each point from its own
    files: what every act on a run of points asks (launch, the gather, the
    transport record and its digest, a reuse): *pending* before its launch
    record, its points as prepared (:func:`pending_words`); once launched,
    its points' state (:func:`points_state`); a launch record, an index or
    a point's folder that does not read, a run an older molbuilder named
    (`runs.older_run`), or a stage its description no longer holds,
    *unreadable*, in its reader's words -- said, never raised.  ``names``
    its stage's file names, read here when not handed in; ``shown``, a
    view's (:func:`points_shown`, which alone asks it)."""
    from ..runrecord import launch_record
    from ..runs import older_run
    from .errors import PrepError
    try:
        if names is None:
            names = calc.home(stage).names
        launch = launch_record(run)
    except (LaunchRecordError, PrepError, OSError) as exc:
        return PointsReading("unreadable", str(exc))
    # AN OLDER MOLBUILDER'S RUN, its index named by its try: not read.
    older = older_run(run, names.stage)
    if older is not None:
        return PointsReading("unreadable", older, launch=launch)
    try:
        if launch is None:
            rows, _running = point_rows(calc, stage, run, names)
            return PointsReading("pending", pending_words(run), tuple(rows))
        state, detail, rows = points_state(calc, stage, run, names,
                                           launch=launch, shown=shown)
    except (LaunchRecordError, OSError) as exc:
        return PointsReading("unreadable", str(exc), launch=launch)
    return PointsReading(state, detail, tuple(rows), launch)


@dataclasses.dataclass(frozen=True)
class StageRows:
    """A STAGE'S POINTS, read once (`engines/vibration-raman.md` § 3.2, *the
    queue*; `execution/runs-of-points.md` § 6): its newest launched run
    (``None`` for none), that run's reading, and what is to come where no run
    was launched or its run took its planners over and lists no point they
    planned yet -- the declaration's ``to_come``, else ``()``."""
    run: Optional[Path]
    reading: Optional[PointsReading]
    to_come: Tuple[dict, ...] = ()

    @property
    def points(self) -> Tuple[dict, ...]:
        """The points to show: what is to come where it is, else the newest
        run's rows."""
        return self.to_come or (self.reading.rows if self.reading else ())


def stage_rows(calc, stage: str, *, run=None,
               reading: Optional[PointsReading] = None,
               source=None) -> StageRows:
    """THE ONE DOOR TO A STAGE'S POINTS (`engines/vibration-raman.md` § 3.2):
    its newest launched run (`materialize.newest_launched`) and that run's
    reading -- ``reading``, handed in by a caller that read ``run`` already,
    used only where ``run`` is that newest run, never read twice -- and the
    declaration's ``to_come`` where no run was launched, or its run took its
    containers' planners over and lists no point they planned yet
    (`runpoints.taken_over_unplanned`; a job waiting to plan) -- a run that
    computes its planners itself, a *Refine Raman* launched cold, has none, its
    points coming with them; nor has a run that does not read.  ``source``,
    handed on to ``to_come``: the stage it takes its planners from, as its
    caller read it (its entry of `displacement_sweep.stage_results`), used
    only where it is of the run the kind's rule names.  A kind that is
    no run of points has none: its newest run alone, unread.  Asked by `status`
    (its ``to_come``), `postprocess.raman_queue` and the weights the Spectra
    page is served (`spectra.raman_stages.weights_of`)."""
    from ..runpoints import index_at, taken_over_unplanned
    from .materialize import newest_launched
    from .points import points_of
    home = calc.home(stage)
    newest = newest_launched(home.dir)
    declared = points_of(calc.task)
    if declared is None:
        return StageRows(newest, None)
    if newest is None:
        return StageRows(None, None, tuple(declared.to_come(
            calc, stage, source=source)))
    if reading is None or run is None or \
            Path(run).resolve() != Path(newest).resolve():
        reading = points_shown(calc, stage, newest, home.names)
    planners = {c.planner.rel for c in declared.containers(calc, stage)}
    if not planners or reading.state == "unreadable":
        return StageRows(newest, reading)
    # ...WHAT IS TO COME where the run took its planners over and they
    # planned nothing yet: one that computes them itself plans its own
    # points once they are done.
    if not taken_over_unplanned(index_at(newest, home.names) or {},
                                planners):
        return StageRows(newest, reading)
    return StageRows(newest, reading, tuple(declared.to_come(
        calc, stage, source=source)))
