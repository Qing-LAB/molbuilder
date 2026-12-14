"""WHAT EACH STAGE WAS PREPARED WITH -- and whether its records still give
it (`job-system.md`, *The task*, *Changed since prepared*; the user,
2026-10-25).

One record, ``prepared-with.json`` at the calculation's root, merged per
stage as ``job-set.json`` is: for each stage a prep prepares, the values it
prepared the stage with -- every setting as resolved for it (the template ⊕
the stage's overrides, `resolve.resolved_ladder`), its points (a rung of
points') and its run card (the job request's values that reach it).
:func:`values_of` is the one function that reads them from a calculation's
records: prep records what it gives (:func:`record`), and `status`, Task
setup, the Results ladder and the launch's own note ask it again of the
records as they read now (:func:`changes`) -- a read that renders and writes
nothing, naming each value that differs, and never a refusal: what cannot be
compared now is said so.  What a stage continues from and a rung's points
are compared too, read off its row in `job-set.json`, where prep wrote them
(:data:`CONTINUES_FROM`, :data:`POINTS`).
Launch decides nothing by it (`job-system.md` § 6.0).
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..runfiles import PREPARED_WITH_FILE as FILENAME

SCHEMA = "molbuilder/prepared-with@2"


def family():
    """WHAT THE RECORD'S READER DECLARES OF ITS FILE (`execution/
    job-contracts.md` § 6.1b), read by the one door, `persist.by_key`: a
    record before @2 held SIESTA's optical values in Ry, and each stage's
    points by their folders, which its plan states now; a stage prepared
    before 2.101.0 recorded no command-line values (:data:`FLAGS`) -- a
    value stated where known, read as none, and kept so by a prep of
    another stage."""
    from ..persist import WRITTEN_BY, Family, KeyChange
    from ..template import IN_RY_BEFORE_2_101, in_electronvolts
    return Family.of(
        SCHEMA, written_by_key=WRITTEN_BY, written_by_since="2.108.0",
        retired={"stages.*.point_folders":
                 "a stage's points by their folders are its plan's now"},
        changes=tuple(
            KeyChange(path=f"stages.*.settings.{name}", since=2,
                      held="it was in Ry", read=in_electronvolts,
                      read_words="read in eV")
            for name in IN_RY_BEFORE_2_101) + (
            KeyChange(path=f"stages.*.{FLAGS}", since=None, absent=True,
                      held="a stage prepared before 2.101.0 recorded no "
                           "command-line values",
                      read=lambda _none, _file: {},
                      read_words="read as none recorded"),))


def _plain(value: Any) -> Any:
    """``value`` as JSON holds it -- a tuple a list, a dataclass a dict --
    so a value recorded and one read now compare as JSON does."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def values_of(calc, stage: str, *, read=None) -> Dict[str, Any]:
    """THE VALUES ``stage`` IS PREPARED WITH, from ``calc``'s records --
    ``settings``: every field of its configuration as resolved for it, but
    the run settings, which are its run card's (`template.run_settings`);
    ``points``: a rung of points' points, in words, else ``None`` -- what a
    difference in them is said with; they are compared by their folders,
    the row's (:func:`_points_moved`);
    ``run_card``: the job request's values that reach it (its run card,
    the calculation's allocation and notification), else ``None``.
    ``calc`` holds the plan as this prep leaves it (its rows merged in);
    ``read`` reads a path's text where a record is this prep's plan's, not
    yet on disk (a rung of points' record, `points.PointsOf.rung_points`).
    Raises ``ValueError`` when the template does not resolve."""
    from ..template import run_settings
    from .ladder import stage_config
    from .points import points_of
    task = calc.task
    cfg = stage_config(task, stage, calc.template_text or "")
    # A RUN SETTING IS THE RUN CARD'S: the resolved configuration holds it
    # at its default, which says nothing the person stated.
    on_the_card = run_settings(task.engine)
    settings = {f.name: _plain(getattr(cfg, f.name))
                for f in dataclasses.fields(cfg)
                if f.name not in on_the_card}
    points = None
    declared = points_of(task)
    if declared is not None:
        # THE DESCRIPTION'S POINTS, where they differ from the prepared ones
        # (`PointsOf.described`): what is compared is the description.
        pts = (declared.described or declared.rung_points)(calc, stage,
                                                           read=read)
        points = [pt.words() for pt in pts] or None
    request = calc.request
    run_card = None
    if request is not None:
        whole = request.to_dict()
        run_card = _plain({
            "execution": request.run_condition(stage),
            "allocation": dataclasses.asdict(request.allocation),
            "notify": whole.get("notify")})
    return {SETTINGS: settings, POINTS: points, RUN_CARD: run_card}


def _stages_in(load, path: Path) -> Dict[str, Dict[str, Any]]:
    """The record's stages, by stage name, from what ``load`` reads of it
    (`persist.read_object`, or a prep plan's) -- or a
    :class:`persist.RecordUnreadable` naming ``path`` when it does not read
    as this record: not text, not JSON, not one object, a stage's entry not
    an object or missing one of :data:`RECORDED_KEYS` -- with the way back;
    read by key at any version, its notes naming it (`persist.file_label`,
    `job-contracts.md` § 6.1b).  READ AS READING READS IT, inside an acting
    verb too: prep and launch only compare this record, and prep writes it
    again (§ 6.1b, *Acting*), so a key it does not know is said and never
    stops them."""
    from ..persist import (WRITTEN_BY, RecordUnreadable, SchemaMismatch,
                           by_key, check_keys, file_label, named_once,
                           reading)
    label = file_label(path)
    try:
        with reading():
            d = by_key(load(path), family(), label=label)
            check_keys(label, d, ("schema", WRITTEN_BY, "stages"), needed=())
            stages = dict(d.get("stages") or {})
            bad = [name for name, entry in stages.items()
                   if not isinstance(entry, dict)]
            if bad:
                raise ValueError(f"stage {bad[0]!r}'s entry is not an object")
            for name, entry in stages.items():
                check_keys(f"{label}: stage {name!r}", entry,
                           RECORDED_KEYS, needed=(SETTINGS, POINTS, RUN_CARD))
    except SchemaMismatch as exc:
        raise RecordUnreadable(named_once(label, exc)) from None
    except ValueError as exc:
        from ..identity import checkpoint_words
        raise RecordUnreadable(
            f"{named_once(label, exc).rstrip('.')} -- prep's record of "
            f"what each stage was prepared with: give it back from the state "
            f"saved before the last prep ({checkpoint_words(path.parent)}), or "
            f"remove it and prepare every group again") from None
    return stages


def path_of(base) -> Path:
    """``<base>/prepared-with.json`` -- for its writer and its reader
    (`architecture.md` A16): the one place the record's name is joined to
    the calculation's folder."""
    return Path(base) / FILENAME


def read(base) -> Dict[str, Dict[str, Any]]:
    """Every stage's recorded values, by stage name -- ``{}`` before any prep
    recorded one; ``ValueError`` naming the file when it does not read
    (:func:`_stages_in`)."""
    from ..persist import read_object
    path = path_of(base)
    if not path.is_file():
        return {}
    return _stages_in(read_object, path)


def record(calc, stages, *, plan, flags=None) -> Path:
    """PREP'S RECORD of ``stages``: each one's values from ``calc``'s records
    as this prep read them, and the values its command line gave
    (``flags``, a `Resources`: :data:`FLAGS`), merged over what the file
    holds, written through ``plan`` (nothing is written until the plan is
    carried out); ``ValueError`` naming the file when what it holds does
    not read."""
    from ..persist import write_json
    from ..identity import stage_key
    path = path_of(calc.base)
    held = (_stages_in(plan.read_object, path)
            if plan.is_file(path) else {})
    given = ({f.name: _plain(getattr(flags, f.name))
              for f in dataclasses.fields(flags)
              if getattr(flags, f.name) not in (None, "")}
             if flags is not None else {})
    for st in stages:
        held = {k: v for k, v in held.items() if stage_key(k) != stage_key(st)}
        held[st] = {**values_of(calc, st, read=plan.read_text),
                    FLAGS: given}
    from ..persist import written_by
    return write_json(path, {"schema": SCHEMA, **written_by(),
                             "stages": held}, plan=plan)


def _words(value: Any) -> str:
    """A value as a person reads it in a difference."""
    if isinstance(value, str):
        return value
    return json.dumps(value)


#: A run card block in the words a person knows it by (`job-request.md`
#: § 3: the run card, the allocation, the notification).
_BLOCK_WORDS = {"execution": "run card", "allocation": "allocation",
                "notify": "notify"}

#: THE BLOCKS THAT HOLD ONLY WHAT THE PERSON STATED -- the run card, as the
#: job request holds it (`JobRequest.run_condition`): a key one side lacks
#: is a value stated, or taken away, and a difference.  The allocation and
#: the notification are every field of their records, so a key one side
#: lacks is a field a molbuilder added or retired, and none.
_STATED = frozenset({"execution"})

#: How a value the person did not state is said in a difference.
_NOT_STATED = "not stated"

#: What a difference is OF (`job-system.md`, *The task*, *Changed since
#: prepared*): the description's values -- ``settings``, ``points`` -- or
#: the job request's, ``run_card``.  A launched group changed in its run
#: card alone is prepared again for its request, its runs kept; one changed
#: in what it computes starts from the beginning.
SETTINGS, POINTS, RUN_CARD = "settings", "points", "run_card"

#: WHAT A STAGE CONTINUES FROM -- a kind of difference read off its row in
#: `job-set.json`, where prep wrote it and launch reads it, never recorded
#: twice (:func:`_continuation_moved`).  A rung's points are read off its
#: row too (`Job.point_folders`, :func:`_points_moved`).
CONTINUES_FROM = "continues_from"

#: THE VALUES PREP'S COMMAND LINE GAVE (``--np``, ``--time``, ...;
#: `placement.LAUNCH_FIELDS`), by their `Resources` field -- recorded beside
#: a stage's values (:func:`record`), never compared: a run card value
#: changed since is said with the one the flag gave its job
#: (:func:`differences`).
FLAGS = "flags"

#: What the record holds of each stage (:func:`values_of`, :data:`FLAGS`):
#: an entry missing one does not read (:func:`_stages_in`).
RECORDED_KEYS = (SETTINGS, POINTS, RUN_CARD, FLAGS)


@dataclasses.dataclass(frozen=True)
class Difference:
    """One value that differs: ``kind`` (:data:`SETTINGS`, :data:`POINTS`,
    :data:`RUN_CARD`, :data:`CONTINUES_FROM`) and ``said``, ``name: was →
    now``."""
    kind: str
    said: str


def differences(was: Dict[str, Any], now: Dict[str, Any]
                 ) -> List[Difference]:
    """Each value that differs, ``name: was → now`` -- the settings by
    their item's name, the run card's by its block and field, the points
    as their list.  **Only what the person changed is a difference**: a
    setting or an allocation field one side holds and the other does not
    is the catalogue's or the request's change between two molbuilders --
    an item added or retired since -- never the person's, and is not
    compared; in a block that holds only what is stated (:data:`_STATED`)
    a key one side lacks is the person's, *run card mpi_np: not stated →
    4*; a run card value prep's command line gave instead is said with it,
    *run card mpi_np: 4 → 6 (prepared with --np 8)* (:data:`FLAGS`).
    A rung's points are compared off its row (:func:`_points_moved`)."""
    out: List[Difference] = []
    flagged = was.get(FLAGS) or {}
    s_was, s_now = was.get(SETTINGS) or {}, now.get(SETTINGS) or {}
    for name in sorted(set(s_was) & set(s_now)):
        if s_was[name] != s_now[name]:
            out.append(Difference(SETTINGS, f"{name}: {_words(s_was[name])}"
                                            f" → {_words(s_now[name])}"))
    rc_was, rc_now = was.get(RUN_CARD) or {}, now.get(RUN_CARD) or {}
    for block in sorted(set(rc_was) & set(rc_now)):
        a, b = rc_was.get(block) or {}, rc_now.get(block) or {}
        said = _BLOCK_WORDS.get(block, block)
        if not isinstance(a, dict) or not isinstance(b, dict):
            if a != b:
                out.append(Difference(
                    RUN_CARD, f"{said}: {_words(a)} → {_words(b)}"))
            continue
        keys = set(a) | set(b) if block in _STATED else set(a) & set(b)
        for key in sorted(keys):
            if a.get(key, _NOT_STATED) != b.get(key, _NOT_STATED):
                out.append(Difference(
                    RUN_CARD, f"{said} {key}: "
                              f"{_words(a.get(key, _NOT_STATED))} → "
                              f"{_words(b.get(key, _NOT_STATED))}"
                              + _given_at_prep(flagged, key)))
    return out


def _given_at_prep(flagged: Dict[str, Any], key: str) -> str:
    """`` (prepared with --np 8)`` when the job request's ``key`` was given
    on prep's command line instead (:data:`FLAGS`; the field by
    `model.AS_RESOURCE`, its flag by `placement.LAUNCH_FIELDS`), else
    ``""``."""
    from .model import AS_RESOURCE
    from .placement import LAUNCH_FIELDS
    field = AS_RESOURCE.get(key, key)
    stated = LAUNCH_FIELDS.get(field)
    if field not in flagged or stated is None or stated.flag is None:
        return ""
    return f" (prepared with {stated.flag} {_words(flagged[field])})"


def changed_words(differences) -> str:
    """A stage changed since it was prepared, in words: each difference as it
    is said (`job-system.md`, *The task*)."""
    return ("changed since prepared: "
            + "; ".join(d.said for d in differences))


def changed_note(differences, *, launched: bool) -> str:
    """A stage changed since it was prepared, as `status` and Task setup say
    it beside its state: each difference, then what it means for the runs
    (`job-system.md`, *The next step*) -- one not launched yet launches as
    prepared; one launched, its runs computed it as prepared."""
    return changed_words(differences) + (
        " -- its runs computed it as prepared" if launched
        else " -- it launches as prepared")


def run_card_only(differences) -> bool:
    """Whether every difference is the job request's (:data:`RUN_CARD`) --
    a launched group so changed is prepared again for its request, its
    runs kept (`job-request.md` § 5).  False for none at all."""
    ds = list(differences)
    return bool(ds) and all(d.kind == RUN_CARD for d in ds)


@dataclasses.dataclass(frozen=True)
class Comparison:
    """``stage``'s records as they read now against what its prep recorded
    (:func:`changes`) -- a note, said and never a refusal (`job-system.md`,
    *Changed since prepared*).  ``differences`` each value that differs
    (:class:`Difference`, ``[]`` when none does); ``uncompared`` why the
    two cannot be compared now, in the words of the reader that refused --
    its record of what it was prepared with does not read or holds no entry
    for it (naming the file), or its description does not give its values
    now (a template that does not read, in its reader's words; one that
    does not resolve) -- else ``None``."""
    differences: List[Difference]
    uncompared: Optional[str] = None


#: How a stage whose records cannot be compared now is said, before its
#: reader's words (:attr:`Comparison.uncompared`).
UNCOMPARED_SAID = "not compared with what it was prepared with"


def changes(calc, stage: str) -> Comparison:
    """WHETHER ``stage`` IS STILL WHAT ITS RECORDS GIVE (:class:`Comparison`)
    -- the one comparison `status`, Task setup, the Results ladder, a
    launch's note and a prep's *nothing to write* ask.  Nothing it meets is
    raised: a record that does not read (:func:`read`), and a description
    that does not give the values now (`values_of`: a template that does not
    read, `persist.FileRefused`, or one that does not resolve), are each
    said in their reader's words as why nothing was compared -- never a
    change, never a refusal."""
    from ..identity import stage_key
    try:
        held = read(calc.base)
    except ValueError as exc:
        return Comparison([], f"{UNCOMPARED_SAID}: {exc}")
    was = next((v for k, v in held.items()
                if stage_key(k) == stage_key(stage)), None)
    if was is None:
        # EVERY PREP RECORDS EACH STAGE IT PREPARES: a record holding none
        # for it is said as one that does not give it, naming the file.
        return Comparison([], f"{UNCOMPARED_SAID}: {path_of(calc.base)} "
                              f"holds no entry for {stage!r}")
    if calc.unread:
        # A TEMPLATE OR JOB REQUEST THAT DOES NOT READ, in a calculation
        # opened as prepared (`calculation.open`): nothing to compare with.
        return Comparison([], f"{UNCOMPARED_SAID}: "
                              + "; ".join(calc.unread))
    try:
        now = values_of(calc, stage)
        moved = _points_moved(calc, stage, was, now)
    except ValueError as exc:
        return Comparison([], f"{UNCOMPARED_SAID}: {exc}")
    return Comparison(differences(_as_its_kind_reads(calc, was), now) + moved
                      + _continuation_moved(calc, stage))


def _as_its_kind_reads(calc, was: Dict[str, Any]) -> Dict[str, Any]:
    """``was``, a stage's record, without the optical values no template of
    its calculation's kind holds (`template.IN_RY_BEFORE_2_101`): their
    default moved at 2.101.0, from 3 Ry to 20 eV, and a record written
    before holds the old one for every stage -- a value that stage's deck
    never read, so no difference (`job-contracts.md` § 6.1b, the
    prepared-with row).  For a calculation described today, both sides
    hold today's default there: nothing it compares changes."""
    from ..template import IN_RY_BEFORE_2_101, catalogue, select
    task = calc.task
    held = {it.name for it in select(catalogue(), engine=str(task.engine),
                                     calculation=str(task.calculation))}
    unread = {n for n in IN_RY_BEFORE_2_101 if n not in held}
    if not unread:
        return was
    return {**was, SETTINGS: {k: v for k, v in (was.get(SETTINGS) or {}).items()
                              if k not in unread}}


def _points_moved(calc, stage: str, was: Dict[str, Any],
                  now: Dict[str, Any]) -> List[Difference]:
    """A RUNG'S POINTS, as its prep wrote them -- the kind's prepared
    points, read off its row (`PointsOf.rung_points`: a transport rung's
    `Job.point_folders`) -- against the ones the description gives now
    (`PointsOf.described`), compared by their folders, never their words: a
    release may reword a point and a folder stays.  Said in the words its
    prep recorded and the description gives now (:data:`POINTS`).  A kind
    whose description gives no other points than prepared (no
    ``described``: a SIESTA vibration's calls, its row's phases) has none to
    compare."""
    from .points import points_of
    declared = points_of(calc.task)
    if declared is None or declared.described is None:
        return []
    if ([pt.rel for pt in declared.rung_points(calc, stage)]
            == [pt.rel for pt in declared.described(calc, stage)]):
        return []
    return [Difference(
        POINTS, f"points: {', '.join(map(str, was[POINTS] or ['none']))}"
                f" → {', '.join(map(str, now[POINTS] or ['none']))}")]


def _continuation_moved(calc, stage: str) -> List[Difference]:
    """WHAT ``stage`` CONTINUES FROM, as its prep wrote it -- its row's,
    the stage its first launch takes a run of (`continuation.source_stage`)
    -- against what the description gives now (`ladder.stage_before`): a
    stage added above it, *continues from: nothing → `warmup`*.  Asked of
    a stage never launched: once launched, its first launch has taken what
    it continues from, and a stage put above it later is not an insertion
    (`project-layout.md` § 4.2).  A stage it was prepared to continue from
    that the description no longer holds is no such difference: nothing
    continues from a stage removed, so the stage waits for its prep, and
    that wait says so (`job-system.md`, *The states*)."""
    from ..identity import stage_key
    from .continuation import source_stage
    from .ladder import stage_before
    from ..runrecord import LaunchRecordError
    from .materialize import ever_launched
    job = calc.job(stage)
    try:
        if job is not None and ever_launched(calc, job):
            return []
    except LaunchRecordError:
        # A LAUNCH RECORD THAT DOES NOT READ: it was launched, and its own
        # row says so in its reader's words (`runstatus`).
        return []
    was = source_stage(calc, stage)
    if was is not None and not calc.task.holds(was):
        return []
    now = stage_before(calc.task, stage, calc.template_text)
    if (was and stage_key(was)) == (now and stage_key(now)):
        return []

    def named(name: Optional[str]) -> str:
        return f"`{name}`" if name else "nothing"
    return [Difference(CONTINUES_FROM,
                       f"continues from: {named(was)} → {named(now)}")]
