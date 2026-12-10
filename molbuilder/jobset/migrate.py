"""Rewrite a calculation an older molbuilder wrote -- the one road for a file
a reader refuses naming this command.  Every record is read once
(:class:`_Records`), every step decided before any file is written, and a
refusal of any step writes nothing.  **Each old file rewritten is kept
beside its new one, once, as** ``<name>.pre-<rule>`` -- the earliest rule it
was written before (:func:`_kept_as`): a plan's code (``w57``), a day,
or a release.  Each change is said, with its rule.

**The job request** (2.27.0, :func:`_split`): a description written before
holds how it runs inside `task.json` (`molbuilder/task@1`) -- its
`allocation`, run cards, groups, `bench` and `notify`.  They move into
`job-request.json`, a file of its own (`execution/job-request.md` § 8); a
stage card's `restart` and `density_fit`, which say what is computed, into
its overrides.

**The records** (:func:`_migrate_records`).  `task.json`: its `calculation`
(W57), a notify block's four values and *never* as ``null`` (W57); a stage's
`enabled` (2026-10-03) -- a ``true`` removed, a stage switched off refused by
name, since whether it runs is the person's; `centre_junction` removed
(2.6.0, the junction enters its calculation as cited); a transport
description's voltages, ``[0.0]`` where it stated none (2.16.3); the
low-bias switch from the word it replaced (2026-10-08); every stage's
`group` in a description written before 2.27.0 (2.7.0,
:func:`_migrate_groups`) -- a prepared stage its job's, the rest the number
above where the ladder allows it; a stage its pair's record retired (the kind
table's `retired`: a SIESTA vibration's `relax`, 2.42.0) folded into the
others, its own role's overrides carried, and its job-request row dropped,
each tagged with that release.  Each `job-set.json` --
the root's and each sweep's: a job's `point`, `finish`, `resumes`,
`placement` and `members` (W57; `members` written as `group` before 2.7.0),
its `phases` (2.42.0) and its `scratch_dir` (2.22.0), each
with the meaning its absence had; the program it runs, onto the job
(`Job.program`, 2.27.0), and a placement's source ``description`` said
``allocation``.

**The machine's record** (:func:`_migrate_machine_record`): a calculation's
copy names its scheduler as a block since 2.10.1 (`configuration.md` § 5
M-2) -- the word it held becomes its kind, each command its kind's own name,
run from PATH as before -- and how a shell there enters its environment,
written ``script_generation`` before 2026-10-02, under its name now,
``env_init``.

**A run's files, named once** (2.60.0, :func:`_migrate_runs`): a run is
one start, its files named once on its stage's stem
(`execution/project-layout.md` § 1.6.1); a run an older molbuilder named
by the try -- ``<stem>-run0<role>``, its session log stamped with the
clock -- has each file renamed, every byte kept and its old name said.  A
run it cannot name so is left as it is, said with its reason, and not read
-- the five reasons of `job-request.md` § 8, decided in
:func:`_migrate_runs`.

**A retired run setting.**  A run setting a release retired
(`template.RETIRED_ITEMS`) leaves `job-set.json`'s jobs and the job request's
run cards; and a job set that carried one was prepared by a molbuilder whose
run scripts took what this one's launch no longer hands them, so each group
is named to prepare again before its next launch, a benchmark its prep anew
(:func:`_prepare_again`).

**The template is read, never rewritten** (:meth:`_Records.template_for`):
one its door or its reader refuses -- one described before molbuilder
2.101.0 among them -- is refused by name, nothing written
(`job-request.md` § 8).
"""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:                      # annotations only
    from ..template_file import TemplateFile
    from .model import JobSet


#: What a calculation holding nothing an older molbuilder wrote IS -- said
#: when a migration finds nothing to rewrite (:func:`migrate_state`).
CURRENT = ("nothing to migrate: it holds nothing an older molbuilder wrote "
           "-- its records are whole, its record of its machine is this "
           "molbuilder's, its runs' files are named as this molbuilder names "
           "them, and its template is one this molbuilder reads")


class MigrateError(ValueError):
    """The calculation cannot be migrated as it stands -- the message says
    why and what to do."""


class MigrationStopped(MigrateError):
    """A migration stopped partway, at a write or a rename that failed --
    written in the calculation's ledger by the migration itself, with what
    it had done (`jobset.planned.Plan.carry_out_or_say`), so its caller
    writes nothing more."""


def _renamed_conflict(old: str, old_value: Any, new: str, new_value: Any,
                      where: str, renamed: str) -> MigrateError:
    """One item under its old name and its new, at two values -- ``where``
    the file, ``renamed`` when or by what rule it was renamed."""
    return MigrateError(
        f"{where} says {old} = {old_value!r} and {new} = {new_value!r}: one "
        f"item, renamed ({renamed}), at two values.  Decide which the "
        f"calculation carries, delete the other, and run the migration "
        f"again; nothing was written.")


#: WHAT A KEY AN OLDER FILE LEFT OUT MEANT, with the rule it was written
#: before -- written in its place, so the rewritten file says what the old
#: one said by omitting it, and the old file kept as that rule's
#: (:func:`_kept_as`).
_TASK_ABSENT = {"calculation": ("optimization", "w57")}
#: A notify block's four, each left out meaning what it did (W57).
_NOTIFY_ABSENT = {"on_scf_converged": False, "every_hours": None,
                  "channels": ["*"], "report": ["*"]}
_JOB_ABSENT = {"point": ({}, "w57"), "finish": (None, "w57"),
               "resumes": (True, "w57"), "placement": (None, "w57"),
               "members": (None, "2026-10-07"),
               # A PREP BEFORE 2.42.0 knew no run in phases.
               "phases": (None, "2.42.0"),
               # A PREP BEFORE 2.22.0 kept no scratch folder: its device
               # deck names the leads' files loose in the run, and a launch
               # again of it empties nothing (`engines/transport.md`
               # § 2a.11); a prep again gives the stage the folder.
               "scratch_dir": (None, "2.22.0")}
#: A job's keys an older molbuilder wrote that nothing reads, each with the
#: release that retired it.
_JOB_RETIRED_KEYS = {"asked": "2.41.0", "written_at": "2.42.0"}
#: THE RELEASE WHOSE READER REFUSED A JOB'S KEY NOTHING READS: a job set
#: holding one was written before it, by the release that wrote the key or by
#: a migration that left the key in place.
_READ_PAST_UNTIL = "2.65.7"
#: A job's key an older file wrote under another name -- renamed, its value
#: kept: the members of the job it was prepared in (2.7.0).
_JOB_RENAMED = {"group": ("members", "2.7.0")}

#: THE RELEASE THE JOB REQUEST BECAME A RECORD OF ITS OWN
#: (`execution/job-request.md` § 8): the rule a description holding it and
#: a plan whose resources name the program were written before.
_SPLIT = "2.27.0"
#: The keys of the job request a description held before it.
_JOB_KEYS = ("allocation", "execution", "bench", "notify")
#: What a run card held before that says what is computed: moved off a
#: stage's card into its overrides (`execution/job-request.md` § 2).
_COMPUTED_ON_CARDS = ("restart", "density_fit")

#: The rules named by their plan's code, at the day each took effect; a
#: rule named by its day says it itself, and every numbered release came
#: after them all (2.0.0, 2026-10-11).
_RULE_DAYS = {"w57": "2026-10-06"}


def _kept_as(path: Path, rules) -> Path:
    """Where an old file is kept beside its rewrite, once -- the catalogue's
    name for it (`runfiles.KEPT_FILE`, ``<name>.pre-<rule>``): the EARLIEST
    of the ``rules`` it was written before, each a plan's code
    (:data:`_RULE_DAYS`), a day or a release; two rules of one day are told apart by
    name, so one file is kept under one name on every run."""
    import re
    from ..template import version_key

    def when(rule: str):
        day = _RULE_DAYS.get(rule, rule)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            return (0, day, (), rule)
        return (1, "", version_key(rule), rule)
    from ..runfiles import KEPT_FILE, fixed_name
    return path.with_name(fixed_name(KEPT_FILE, kept=path.name,
                                     rule=min(rules, key=when)))


class _Writes(dict):
    """EVERY FILE THIS MIGRATION REWRITES, once: ``{path: (its write, the
    rules it was written before)}`` -- its write its owner's writer, taking
    the plan it writes into (`jobset.planned.Plan`).  Two steps rewriting
    one file give one write: the later step's is built on the body the
    earlier decided, and the rules gather, so the old file is kept once,
    under the earliest (:func:`_kept_as`)."""

    def add(self, path: Path, write, rules) -> None:
        _old, had = self.get(path, (None, frozenset()))
        self[path] = (write, had | frozenset(rules))


def _refused_rewrite(path: Path, exc: Exception) -> "MigrateError":
    """A rewritten record its reader would still refuse -- said once."""
    return MigrateError(f"{path} rewritten would still be refused, so "
                        f"nothing was written: {exc}")


def _read_raw(path: Path, translates=(), way: Optional[str] = None) -> dict:
    """A record's JSON as it lies, for a rewrite -- one that does not read
    as one JSON object is no older molbuilder's, and is the migration's
    refusal, never a traceback.  No schema is asked of the read: an older
    major is what a migration reads -- the ones it ``translates``, each
    record's, asked after it (:func:`_translated`, with its family's
    ``way``)."""
    from ..persist import read_object
    try:
        got = read_object(path)
    except (OSError, ValueError) as exc:
        raise _unreadable(path, exc) from None
    if translates:
        _translated(path, got.get("schema"), translates, way)
    return got


def _translated(path: Path, got, translates,
                way: Optional[str] = None) -> None:
    """A record of a version this migration translates (``translates``, its
    owner's schemas) -- any other refused by name before anything is
    decided, nothing written: `jobset migrate` does not translate it, and
    its way on is its family's (`execution/job-contracts.md` § 6.1) -- an
    older one belongs to a calculation described before the setup this
    molbuilder reads, or before its family's own cut (``way``: a plan's,
    `calcdirs.PLAN_SINCE`), and is described again; a later one is opened
    with the molbuilder that wrote it.  Never *current*, and never a
    rewrite its reader *would still refuse*: no rewrite of it is this
    migration's."""
    from ..calcdirs import DESCRIBE_AGAIN
    from ..persist import check_schema
    try:
        check_schema(str(got or ""), translates, label=path.name,
                     way=way or DESCRIBE_AGAIN)
    except ValueError as exc:
        raise _not_translated(path, exc) from None


def _unreadable(path: Path, exc: Exception) -> "MigrateError":
    """A record this migration cannot read at all, in its reader's words --
    said once (:func:`_read_raw`, :func:`_own_warm_files_translated`)."""
    return MigrateError(f"{path} does not read ({exc}); nothing was "
                        f"written.")


def _not_translated(path: Path, exc: "Exception | str") -> "MigrateError":
    """A file of a version this migration does not translate, in its
    reader's words -- said once (:func:`_translated`, :func:`_template_read`,
    :func:`_migrate_machine_record`, :func:`_what_it_does_not_translate`)."""
    return MigrateError(f"`jobset migrate` does not translate {path.name}, "
                        f"so nothing was written: {exc}")


@dataclass
class _Records:
    """EVERY RECORD OF THE CALCULATION, READ ONCE, RAW -- migrate's own
    exception to A16 (`architecture.md`): the readers refuse a file an
    older molbuilder wrote, so migrate reads the bytes through the owners'
    paths (`task.path_of`, `JobSet.path_of`), and decides every rewrite on
    these bodies; every step reads them here.  The
    machine's record is read once by its own step, which rewrites it
    (:func:`_migrate_machine_record`); no step reads or rewrites a run's
    records -- a run's files an older grammar named are renamed by their own
    step, by name alone (:func:`_migrate_runs`).  The write keeps each old
    file, byte for byte, beside its new one."""
    base: Path
    #: `task.json` as it lies, decided in place by the records step.
    task: dict
    #: Each plan's body by its folder -- the root's and each sweep's bench
    #: container's (`materialize.sweep_set_dirs`) -- decided in place.
    jobsets: Dict[Path, dict]
    #: The template (`template_file.of`), read by the first step that knows the
    #: calculation's label -- derived, never stored (`Task.label`) -- and
    #: held for every later one; ``None`` when there is none.
    template: Optional["TemplateFile"] = None
    _template_read: bool = False

    #: The job request as the records step decided it -- ``None`` until
    #: then (:func:`_migrate_records`); the job-set step names each group's
    #: prep by it (:func:`_prepare_again`).
    request: Any = None
    #: The stages the records step folded into another (the kind table's
    #: `retired`), each with the release that retired it: what the job
    #: request's rows drop with them.
    folded_stages: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def read(cls, base: Path) -> "_Records":
        from .. import calcdirs
        from .. import task as _task
        from ..calculation import refusal
        from .materialize import sweep_set_dirs
        from .model import SCHEMA as JOBSET_SCHEMA
        from .model import JobSet
        if not calcdirs.described(base):
            raise MigrateError(refusal(base))
        obj = _read_raw(_task.path_of(base), _task.MIGRATES)
        # ANOTHER LAYOUT, refused before any rule is asked: a layout is
        # never rewritten (`engines/stages.md` § 6.7).
        try:
            _task.refuse_another_layout(obj)
        except ValueError as exc:
            raise MigrateError(str(exc)) from None
        jobsets: Dict[Path, dict] = {}
        for folder in [base, *sweep_set_dirs(base)]:
            path = JobSet.path_of(folder)
            if path.is_file():
                jobsets[folder] = _read_raw(
                    path, (JOBSET_SCHEMA,),
                    way=calcdirs.described_before(calcdirs.PLAN_SINCE))
        _own_warm_files_translated(base)
        _own_template_translated(base)
        return cls(base=base, task=obj, jobsets=jobsets)

    def template_for(self, label: str) -> Optional["TemplateFile"]:
        """The calculation's template, read once through its door
        (`template_file.of`) -- never rewritten: one the door refuses is
        refused by name, nothing written.  Its version and whether it reads
        were asked first (:func:`_own_template_translated`)."""
        if not self._template_read:
            from ..template_file import of as template_of
            try:
                self.template = template_of(self.base, label)
            except ValueError as exc:
                raise MigrateError(str(exc)) from exc
            self._template_read = True
        return self.template


def _template_read(template: "TemplateFile"):
    """The template, read by its reader -- or refused by name, nothing
    written (`job-request.md` § 8), so a template that does not read never
    ends in a Python traceback.  One of a version this migration does not
    translate -- every version but the one its reader reads -- says so,
    with its family's way on (:func:`_translated`)."""
    from .. import template as _T
    from ..persist import SchemaMismatch
    try:
        return _T.read_template(template.text)
    except SchemaMismatch as exc:
        raise _not_translated(template.path, exc) from None
    except ValueError as exc:
        raise MigrateError(f"{template.path.name} does not read, so nothing "
                           f"was written: {exc}") from exc


def _own_template_translated(base: Path) -> None:
    """The calculation's template, of a version this migration does not
    translate -- every version but the one its reader reads -- or one that
    does not read, refused by name before any step decides
    (`job-request.md` § 8: *first*), so no step's refusal asks for an edit
    the template's would make wasted.  The label that names the template is
    the description's, which the steps rewrite, so the folder's template is
    found here by its role (`runfiles.find_by_role`); its door asks the rest
    (:meth:`_Records.template_for`)."""
    from ..runfiles import ROLE_TEMPLATE, find_by_role
    from ..template_file import TemplateFile
    for path in find_by_role(base, ROLE_TEMPLATE):
        _template_read(TemplateFile(path, path.read_text(encoding="utf-8")))


def _own_warm_files_translated(base: Path) -> None:
    """The calculation's own warm-file list, when it keeps one
    (`job-contracts.md` § 4.2a): no step rewrites it, so one of a version
    this migration does not translate -- every version but the one its
    reader reads -- is refused by name (:func:`_translated`), never left
    for a calculation called *current*."""
    import tomllib

    from ..warmfiles import SCHEMA, path_of
    path = path_of(base)
    if not path.is_file():
        return
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _unreadable(path, exc) from None
    _translated(path, raw.get("schema"), (SCHEMA,))


def _migrate_groups(rec: "_Records", obj: dict) -> List[str]:
    """Every stage's `group` (2026-10-11, plan § 5aa M1), written into the
    raw description ``obj`` -- a line saying the numbers, or ``[]`` when
    every stage states one.  A stage prepared takes the group its job
    records (`Job.members`; prepared alone, a group of its own); one not
    prepared repeats the number above only where the stage above is not
    prepared either, no stage of that group is one it builds on
    (`ladder.upstream_of`) and their run cards state what one job's
    members share (`group.card_shares`) -- else one more.  A prepared
    group whose members are not one after another in the ladder cannot be
    stated by a number, and is refused by name: which jobs to keep is the
    person's.
    A description written since the split (`task@2`) holds no group -- its
    groups are its job request's (`execution/job-request.md` § 3.3)."""
    stages = obj.get("stages")
    if not isinstance(stages, list) or all(
            not isinstance(st, dict) or "group" in st for st in stages):
        return []
    from ..identity import stage_key
    from ..task import Task
    from .commands import rollback
    from .group import may_join
    base = rec.base
    # THE LADDER'S LINKS do not depend on the numbers: read on the
    # description (:func:`_description_view`), each stage's run card the
    # job request's, every stage a group of its own...
    task = Task.from_dict(_description_view(obj))
    cards = _cards_view(obj, task)
    # ...AND THE TEMPLATE, as it lies: migrate never rewrites it.
    template = rec.template_for(task.label)
    text = template.text if template is not None else None
    # THE JOB SET AS AN OLDER PREP WROTE IT -- a description with no group
    # is one 2.7.0 never prepared, and before it a job's members were
    # written under `group` (`_JOB_RENAMED`).
    jobs = {stage_key(j["name"]): [stage_key(n) for n in (j.get("group")
                                                            or [j["name"]])]
            for j in ((rec.jobsets.get(base) or {}).get("jobs") or [])}
    names = [st.name for st in task.stages]
    groups: List[int] = []
    members: List[str] = []
    for i, name in enumerate(names):
        job = jobs.get(stage_key(name))
        above = names[i - 1] if i else None
        if job is not None and job[0] != stage_key(name):
            # a later member of a prepared job: the stage above is its
            # member before it, or the job cannot be stated by a number
            if above is None or stage_key(above) not in job:
                raise MigrateError(
                    f"`{name}` was prepared in one job with "
                    f"{', '.join(f'`{n}`' for n in job if n != stage_key(name))}"
                    f", which the ladder does not hold one after another -- "
                    f"a group is stages one after another, so no number states that job.  Which to keep "
                    f"is yours, the migration run again after: remove the "
                    f"stage between from the description, or "
                    + rollback("that prep", base=base))
            groups.append(groups[-1])
            members.append(name)
            continue
        joins = (job is None and above is not None
                 and jobs.get(stage_key(above)) is None
                 and may_join(task, cards, name, members, text))
        groups.append(groups[-1] if joins else (groups[-1] + 1 if groups
                                                else 1))
        members = members + [name] if joins else [name]
    for st, g in zip(stages, groups):
        st["group"] = g
    return [f"stages' groups {' '.join(map(str, groups))} (2026-10-11: "
            f"each stage states the job it runs in -- a prepared one its "
            f"job's, the rest the number above where the ladder allows it "
            f"and the run cards agree on what one job's members share)"]


def _description_view(obj: dict) -> dict:
    """``obj`` -- a raw description, before the split or after -- as the
    description alone: what is computed, the job request's keys left out
    (`execution/job-request.md` § 1), at the schema the reader reads -- and
    what a stage's run card said of what is computed (`restart`,
    `density_fit`) among its overrides, as the split leaves it, so every
    step reads the ladder the migration writes (§ 8)."""
    from ..task import SCHEMA
    out = {k: v for k, v in obj.items() if k not in _JOB_KEYS}
    out["schema"] = SCHEMA
    varies = list(obj.get("varies") or [])
    stages = []
    for st in (obj.get("stages") or []):
        if not isinstance(st, dict):
            stages.append(st)
            continue
        own = st.get("execution") or {}
        moved = {k: own[k] for k in _COMPUTED_ON_CARDS if k in own}
        view = {k: v for k, v in st.items()
                if k not in ("group", "execution")}
        if moved:
            view["overrides"] = {**(view.get("overrides") or {}), **moved}
            varies = list(dict.fromkeys([*varies, *moved]))
        stages.append(view)
    out["stages"] = stages
    if "varies" in obj or varies:
        out["varies"] = varies
    return out


def _cards_view(obj: dict, task):
    """The run cards ``obj`` holds -- the calculation's and each stage's --
    as a job request, each stage a group of its own: what the groups' rule
    reads of what a job shares (`group.card_shares`)."""
    from ..job_request import JobRequest, StageRequest
    by = {st.get("name"): st for st in (obj.get("stages") or [])
          if isinstance(st, dict)}
    return JobRequest(
        stages={st.name: StageRequest(
            group=i + 1, execution=dict((by.get(st.name) or {})
                                        .get("execution") or {}))
                for i, st in enumerate(task.stages)},
        execution=dict(obj.get("execution") or {}),
        engine=str(task.engine), calculation=str(task.calculation))


def _retired_off(values: dict) -> List[str]:
    """EACH RUN SETTING A RELEASE RETIRED (`template.RETIRED_ITEMS`), out of
    ``values`` (changed in place) -- a run card, or a job's resources.  The
    names taken out, in order."""
    from .. import template as _T
    gone = [k for k in values if _T.retired(k) is not None]
    for k in gone:
        values.pop(k)
    return gone


def _cards_off(body: dict) -> List[Tuple[Optional[str], str]]:
    """Each retired run setting off a job request's run cards -- the
    calculation's and each stage's, ``body`` changed in place
    (:func:`_retired_off`): ``(stage or None, name)`` each."""
    off = [(None, k) for k in _retired_off(body.get("execution") or {})]
    for n, row in (body.get("stages") or {}).items():
        own = row.get("execution") if isinstance(row, dict) else None
        if isinstance(own, dict):
            off += [(n, k) for k in _retired_off(own)]
    return off


def _cards_said(jr_name: str, off) -> List[str]:
    """What :func:`_cards_off` took out, a line each."""
    from .. import template as _T
    return [f"{jr_name}: {k} removed from "
            + ("the calculation's run card" if n is None
               else f"stage {n!r}'s run card")
            + f" ({_T.RETIRED_ITEMS[k].why})" for n, k in off]


def _split(rec: "_Records", obj: dict, task) -> Tuple[dict, dict, List[str]]:
    """THE JOB REQUEST, A RECORD OF ITS OWN (`execution/job-request.md`
    § 8): ``(the description, the job request, a line per change)`` from
    ``obj``, a description written before.  Each stage's group and run card
    and the calculation's `allocation`, card, `bench` and `notify` move into
    the job request; a stage card's `restart` and `density_fit` into its
    overrides, `varies` gaining them.  A `bench` row naming what is
    computed is refused by name."""
    from ..job_request import SCHEMA
    from ..runfiles import JOB_REQUEST_FILE, TASK_FILE
    said: List[str] = []
    desc = _description_view(obj)
    bench = dict(obj.get("bench") or {})
    measured = sorted(set(bench) & set(_COMPUTED_ON_CARDS))
    if measured:
        raise MigrateError(
            f"{TASK_FILE}'s bench measures {', '.join(map(repr, measured))}, "
            f"which say{'s' if len(measured) == 1 else ''} what is computed, "
            f"never how fast -- a benchmark measures run settings alone"
            f".  Remove "
            f"{'it' if len(measured) == 1 else 'them'} from the bench, then "
            f"run the migration again; nothing was written.")
    # WHAT A STAGE'S CARD SAID OF WHAT IS COMPUTED is already among its overrides
    # in ``desc`` (`_description_view`).
    card = dict(obj.get("execution") or {})
    stages: Dict[str, dict] = {}
    for st, raw in zip(desc["stages"], obj.get("stages") or []):
        own = dict(raw.get("execution") or {})
        moved = {k: own.pop(k) for k in _COMPUTED_ON_CARDS if k in own}
        said += [f"stage {st['name']!r} {k} = {v!r}: off its run card, "
                 f"into its overrides -- it says what is computed"
                 for k, v in moved.items()]
        stages[st["name"]] = {"group": raw.get("group"),
                              **({"execution": own} if own else {})}
    request = {"schema": SCHEMA,
               **({"allocation": obj["allocation"]}
                  if obj.get("allocation") else {}),
               **({"execution": card} if card else {}),
               "stages": stages,
               **({"bench": bench} if bench else {}),
               **({"notify": obj["notify"]} if obj.get("notify") else {})}
    said.insert(0, f"how it runs -- its allocation, run cards, groups, bench "
                   f"and reports -- moved into {JOB_REQUEST_FILE}, a record of "
                   f"its own")
    return desc, request, said


def _migrate_records(rec: "_Records"):
    """`task.json`, `job-request.json` and every `job-set.json` of the
    calculation, each key an older file left out given the meaning its absence
    had, and a key a release retired removed -- on the bodies read once
    (:class:`_Records`), since the readers refuse such a file, and each
    rewritten file checked by its reader.  One function per record, so no
    record's names reach another's.  Nothing is written here: returns what
    changed (a line each), the files to write (:class:`_Writes`) and the
    description as rewritten; the bodies in ``rec`` are the decided ones."""
    said: List[str] = []
    writes = _Writes()
    task, request_body = _migrate_description(rec, said, writes)
    _migrate_request(rec, task, request_body, said, writes)
    _migrate_job_sets(rec, said, writes)
    return said, writes, task


def _migrate_description(rec: "_Records", said: List[str], writes: "_Writes"):
    """`task.json`: returns the description as rewritten and, for one written
    before the split, the job request's body taken out of it (``None`` for any
    other)."""
    import json

    from ..task import FILENAME as TASK_FILENAME
    from ..task import (SCHEMA_BEFORE_SPLIT, Task, never_as_zero, path_of,
                        write_task)
    base = rec.base
    task_path = path_of(base)
    obj = rec.task
    lines: List[Tuple[str, str]] = []          # (what changed, its rule)
    before_split = str(obj.get("schema") or "") == SCHEMA_BEFORE_SPLIT
    for key, (meant, rule) in _TASK_ABSENT.items():
        if key not in obj:
            obj[key] = meant
            lines.append((f"{key} = {meant!r} (it was left out)", rule))
    # `enabled` ON A STAGE, retired 2026-10-03 (`engines/stages.md` § 2): a
    # stage is in the description or it is not.  A `true` is what the key
    # meant by its absence since, and is taken out; a stage switched OFF is
    # one the old file did not run, and whether it now runs or leaves the
    # description is the person's -- refused by name.
    for st in obj.get("stages") or ():
        if not (isinstance(st, dict) and "enabled" in st):
            continue
        name = st.get("name", "?")
        if st["enabled"] is not True:
            raise MigrateError(
                f"stage {name!r} is switched off (\"enabled\": "
                f"{json.dumps(st['enabled'])}) -- a stage has no on/off switch since "
                f"2026-10-03: it is in the description or it is not"
                f", and which this one is, is yours.  "
                f"Remove the stage from {TASK_FILENAME} to leave it out, or "
                f"its \"enabled\" to run it, then run the migration again; "
                f"nothing was written.")
        st.pop("enabled")
        lines.append((f"stages[{name}].enabled removed (2026-10-03: a "
                      f"stage has no on/off switch)", "2026-10-03"))
    _fold_retired_stage(rec, obj, lines)
    if obj.pop("centre_junction", None) is not None:
        # RETIRED IN 2.6.0: the junction enters its calculation as cited
        # (`model/structure-periodicity.md` § 6.0).
        lines.append(("centre_junction removed (2.6.0: the junction enters "
                      "its calculation as cited)", "2.6.0"))
    bias = obj.get("bias")
    if obj.get("calculation") == "transport" and (
            bias is None
            or (isinstance(bias, dict) and not bias.get("voltages_v"))):
        # THE SINGLE BIAS, STATED (`engines/transport.md` § 2a.10, 2.16.3):
        # `molbuilder describe` with no `--bias` wrote no voltages before, and the
        # reader refuses a transport description stating none.
        obj["bias"] = {**(bias or {}), "voltages_v": [0.0]}
        lines.append(("bias.voltages_v = [0.0] (2.16.3: a transport "
                      "description states its voltages -- the single bias; "
                      "it stated none)", "2.16.3"))
    bias = obj.get("bias")
    if (isinstance(bias, dict) and len(bias.get("voltages_v") or []) > 1
            and "low_bias_approximation" not in bias):
        # THE SWITCH, from the word it replaced (`engines/transport.md`
        # § 2a.10, 2026-10-08): `low-bias` was the approximation;
        # `re-converged`, and a list written before either was stated, ran
        # the device at every voltage.
        old = bias.pop("treatment", None)
        bias["low_bias_approximation"] = old == "low-bias"
        lines.append((f"bias.low_bias_approximation = "
                      f"{bias['low_bias_approximation']} (from "
                      f"{'treatment ' + repr(old) if old else 'a list run at every voltage'})",
                      "2026-10-08"))
    notify = obj.get("notify")
    if isinstance(notify, dict) and notify:
        for key, meant in _NOTIFY_ABSENT.items():
            if key not in notify:
                notify[key] = meant
                lines.append((f"notify.{key} = {meant!r} (it was left out)",
                              "w57"))
        if never_as_zero(notify.get("every_hours")):
            notify["every_hours"] = None
            lines.append(("notify.every_hours = None (0 was never)", "w57"))
    from ..resolve import ResolveError
    try:
        grouped = _migrate_groups(rec, obj) if before_split else []
    except MigrateError:
        raise
    except (ValueError, ResolveError) as exc:
        # THE LADDER'S LINKS ARE READ ON THE DESCRIPTION AND ITS TEMPLATE: one
        # either refuses as it stands is said in its reader's words.
        raise MigrateError(f"{task_path.name}: its stages' groups cannot be "
                           f"decided, so nothing was written: {exc}") from None
    lines += [(ln, "2.7.0") for ln in grouped]
    request_body = None
    if before_split:
        try:
            view = Task.from_dict(_description_view(obj))
        except ValueError as exc:
            raise _refused_rewrite(task_path, exc) from None
        desc, request_body, split_said = _split(rec, obj, view)
        lines += [(ln, _SPLIT) for ln in split_said]
    else:
        desc = obj
    try:
        task = Task.from_dict(desc)
    except ValueError as exc:
        raise _refused_rewrite(task_path, exc) from None
    if lines:
        writes.add(task_path, partial(write_task, base, task),
                   {rule for _ln, rule in lines})
        said += [f"{TASK_FILENAME}: {ln}" for ln, _rule in lines]
    return task, request_body


def _fold_retired_stage(rec: "_Records", obj: dict, lines: list) -> None:
    """A stage older versions wrote that the pair no longer holds, folded into
    the others (below); ``lines`` takes what changed and its rule."""
    from ..task import FILENAME as TASK_FILENAME
    # A STAGE OLDER VERSIONS WROTE THAT THE PAIR NO LONGER HOLDS beside its
    # others (the kind table's `retired`, `execution/architecture.md`
    # § 3.3) -- a SIESTA vibration's `relax`, since 2.42.0 one run in
    # phases (`engines/vibration.md` § 5.11, part 9): folded into the others,
    # its overrides carried; a value the stages state otherwise is refused
    # by name.
    from ..kind_table import pair
    _part = pair(str(obj.get("calculation", "")),
                 str((obj.get("engine") or {}).get("name", "")))
    retired = _part.retired if _part is not None else None
    if retired is not None:
        from ..identity import stage_key
        stages = [st for st in (obj.get("stages") or [])
                  if isinstance(st, dict)]
        old = [st for st in stages
               if stage_key(str(st.get("name", "")))
               == stage_key(retired.stage)]
        if old and len(stages) > 1:
            relax = old[0]
            rest = [st for st in stages if st is not relax]
            # THE RETIRED ROLE'S OWN ITEMS go onto the others (§ 5.11, part 9):
            # those whose `stages` name that role and no other of the kind
            # -- an item every role reads, alone or as a set (`scf`), is
            # the others' to state.  Any other value the retired stage set
            # for its own run is a conflict, named -- one run of points
            # computes every phase at one value.
            from ..kind_table import kind
            from ..template import catalogue, select
            others = set(kind(_part.kind).role_names) - {retired.role}
            role_items = {
                it.name for it in select(catalogue(), engine=_part.engine,
                                         stages=(retired.role,))
                if it.stages and not set(it.stages) & others}
            overrides = dict(relax.get("overrides") or {})
            carried = {k: v for k, v in overrides.items()
                       if k in role_items}
            foreign = [k for k in overrides if k not in role_items]
            for st in rest:
                own = dict(st.get("overrides") or {})
                clash = sorted(
                    [k for k in carried if k in own and own[k] != carried[k]]
                    + [k for k in foreign if own.get(k) != overrides[k]])
                if clash:
                    raise MigrateError(
                        f"stage {relax.get('name')!r} overrides "
                        f"{', '.join(clash)}, which stage {st.get('name')!r} "
                        f"does not state the same way -- one run of points "
                        f"carries one value for each, every phase computed "
                        f"at it: state "
                        f"{'it' if len(clash) == 1 else 'them'} on "
                        f"{st.get('name')!r} or remove "
                        f"{'it' if len(clash) == 1 else 'them'}, in "
                        f"{TASK_FILENAME}, then run the migration again; "
                        f"nothing was written.")
                if carried:
                    st["overrides"] = {**own, **carried}
            obj["stages"] = rest
            rec.folded_stages[str(relax.get("name"))] = retired.since
            lines.append((
                f"stage {relax.get('name')!r} folded into "
                f"{', '.join(repr(st.get('name')) for st in rest)} "
                f"({retired.since}: {retired.why}"
                + (f"; its overrides {', '.join(sorted(carried))} carried"
                   if carried else "") + ")", retired.since))


def _migrate_request(rec: "_Records", task, request_body, said: List[str],
                     writes: "_Writes") -> None:
    """`job-request.json`: written from the body the split took out of the
    description, or the one beside it read raw and rewritten; ``rec.request``
    holds it for every later step."""
    from .. import job_request as _jr
    from .. import template as _T
    base = rec.base
    jr_path = _jr.path_of(base)
    if request_body is not None:
        if jr_path.exists():
            raise MigrateError(
                f"{jr_path.name} is already there beside a description "
                f"written before it -- which of the two says how the "
                f"calculation runs is yours to decide: remove one, then run "
                f"the migration again; nothing was written.")
        off_cards = _cards_off(request_body)
        try:
            rec.request = _jr.from_dict(request_body, task)
        except ValueError as exc:
            raise _refused_rewrite(jr_path, exc) from None
        writes.add(jr_path, partial(_jr.write, base, rec.request),
                   frozenset())
        said.append(f"{jr_path.name}: written -- how the calculation runs, "
                    f"a record of its own ({_SPLIT})")
        said += _cards_said(jr_path.name, off_cards)
    else:
        # THE JOB REQUEST BESIDE IT, read raw (A16, migrate's exception) --
        # what every later step composes the calculation with.
        body = _read_raw(jr_path, (_jr.SCHEMA,))
        # EACH CHANGE UNDER ITS OWN RULE: a retired stage's row its
        # release's, a retired run setting its.  A run setting a release
        # retired comes off every card -- the calculation's and each
        # stage's (`template.RETIRED_ITEMS`).
        off_cards = _cards_off(body)
        rules = {_T.RETIRED_ITEMS[k].at for _n, k in off_cards}
        changed = bool(rules)
        # A STAGE FOLDED INTO ANOTHER (the kind table's `retired`) takes its
        # row with it; the stage it was folded into keeps its own.
        folded = {n: since for n, since in rec.folded_stages.items()
                  if n in (body.get("stages") or {})}
        if folded:
            body["stages"] = {k: v for k, v in body["stages"].items()
                              if k not in folded}
            # THE NUMBERS AGAIN FROM 1, each stage keeping who it shares a
            # job with -- the page's rule for a stage removed
            # (`web/task-setup.md` § 5.3; `job-request.md` § 3.3: the first
            # stage is group 1).
            kept = [st.name for st in task.stages
                    if isinstance(body["stages"].get(st.name), dict)]
            numbers: list = []
            for n in kept:
                if body["stages"][n].get("group") not in numbers:
                    numbers.append(body["stages"][n].get("group"))
            for n in kept:
                body["stages"][n]["group"] = (
                    numbers.index(body["stages"][n].get("group")) + 1)
            changed = True
            rules |= set(folded.values())
        try:
            rec.request = _jr.from_dict(body, task)
        except ValueError as exc:
            raise _refused_rewrite(jr_path, exc) from None
        if changed:
            writes.add(jr_path, partial(_jr.write, base, rec.request), rules)
        said += [f"stage {n!r}'s row dropped with the stage ({since})"
                 for n, since in folded.items()]
        said += _cards_said(jr_path.name, off_cards)


def _migrate_job_sets(rec: "_Records", said: List[str],
                      writes: "_Writes") -> None:
    """Every `job-set.json` of the calculation -- the root's and each
    benchmark's."""
    from .. import template as _T
    from ..persist import json_text
    from .model import JobSet
    base = rec.base
    again: List[Tuple[bool, str]] = []
    for folder, d in rec.jobsets.items():
        js_path = JobSet.path_of(folder)
        missing, renamed, dropped = set(), set(), set()
        split = 0
        retired_res: set = set()
        touched = 0
        for job in d.get("jobs") or []:
            before = json_text(job)
            # THE PROGRAM IS THE JOB'S (`Job.program`, 2.27.0), and a
            # placement's source that was the description, the allocation's.
            res = job.get("resources")
            # A RUN SETTING A RELEASE RETIRED, out of the job's allocation
            # (`template.RETIRED_ITEMS`).
            if isinstance(res, dict):
                retired_res |= set(_retired_off(res))
            if isinstance(res, dict) and "program" in res:
                job["program"] = res.pop("program")
                split += 1
            elif "program" not in job:
                job["program"] = None
                split += 1
            src = (job.get("placement") or {}).get("from")
            if isinstance(src, dict) and "description" in src.values():
                job["placement"]["from"] = {
                    k: ("allocation" if v == "description" else v)
                    for k, v in src.items()}
                split += 1
            old = {o: n for o, (n, _rule) in _JOB_RENAMED.items()
                   if o in job and n not in job}
            for o, n in old.items():
                job[n] = job.pop(o)
            # A KEY NOTHING READS, out of the job (`Job.from_dict` refuses
            # it): `asked` and `written_at`.  Written before the release
            # whose reader refuses them (:data:`_READ_PAST_UNTIL`) -- an
            # earlier migration left them in place.
            for k in [k for k in _JOB_RETIRED_KEYS if k in job]:
                job.pop(k)
                dropped.add(k)
            gaps = {k: v for k, (v, _rule) in _JOB_ABSENT.items()
                    if k not in job}
            if gaps or old:
                job.update(gaps)
                missing |= set(gaps)
                renamed |= set(old)
            touched += json_text(job) != before
        if not touched:
            continue
        try:
            rewritten = JobSet.from_dict(d)
        except (ValueError, KeyError, TypeError) as exc:
            raise _refused_rewrite(js_path, exc) from None
        writes.add(js_path, partial(rewritten.write, folder),
                   {_JOB_ABSENT[k][1] for k in missing}
                   | {_JOB_RENAMED[o][1] for o in renamed}
                   | ({_READ_PAST_UNTIL} if dropped else set())
                   | ({_SPLIT} if split else set())
                   | {_T.RETIRED_ITEMS[k].at for k in retired_res})
        said.append(f"{js_path.relative_to(base)}: "
                    f"{touched} job(s) -- "
                    + "; ".join(
                        ([f"given {', '.join(k for k in _JOB_ABSENT if k in missing)}"
                          f" (left out, as their absence meant)"]
                         if missing else [])
                        + [f"`{o}` renamed `{_JOB_RENAMED[o][0]}`"
                           for o in sorted(renamed)]
                        + [f"`{k}` removed, which nothing reads since "
                           f"{_JOB_RETIRED_KEYS[k]} ({_READ_PAST_UNTIL})"
                           for k in sorted(dropped)]
                        + ([f"the program onto the job, a placement's source "
                            f"`description` said `allocation` ({_SPLIT})"]
                           if split else [])
                        + [f"{k} removed from each job's resources "
                           f"({_T.RETIRED_ITEMS[k].why})"
                           for k in sorted(retired_res)]))
        # PREPARED BY AN OLDER MOLBUILDER, whose run scripts took what this
        # one's launch no longer hands them: each group is prepared again
        # before its next launch -- a launched group's runs kept, what it
        # computes unchanged (`execution/job-request.md` § 8); a
        # benchmark's trials by their benchmark's prep anew.
        if retired_res:
            way = _prepare_again(folder, rewritten, rec)
            if way:
                again.append((folder == base, way))
    # A BENCHMARK'S WAY BACK FIRST: the state it restores is older than
    # the root's prep the last line asks for.
    said += ([w for root, w in again if not root]
             + [w for root, w in again if root])


def _prepare_again(folder: Path, js: "JobSet", rec: "_Records"
                   ) -> Optional[str]:
    """The way on for a job set an older molbuilder prepared (a run setting
    it carried retired since), ``js`` as this migration rewrites it: its
    groups prepared again; a benchmark's prep anew where a trial is not yet
    launched -- a launched one its launch passes over (`submit._plan_trial`,
    the same test), so nothing for a benchmark measured whole.  The one
    composer of each (`commands`)."""
    from ..runrecord import LaunchRecordError
    from .commands import block, prep_group_lines, rollback
    base = rec.base
    from .materialize import latest_attempt, newest_launched
    from .model import JobSet
    from .naming import job_dir_names
    where = JobSet.path_of(folder).relative_to(base)
    head = (f"{where}: prepared by an older molbuilder, whose run scripts "
            f"take what this one's launch no longer hands them -- ")
    if folder != base:
        dirs = job_dir_names(js)
        try:
            waiting = any(
                (run := latest_attempt(base / dirs[j.name])) is not None
                and newest_launched(base / dirs[j.name]) != run
                for j in js.jobs)
        except LaunchRecordError as exc:
            raise MigrateError(f"{exc}; nothing was written") from None
        if not waiting:
            return None
        return (head + "a trial not yet launched would be refused at its "
                "start: " + rollback("the benchmark's prep", base=base)
                + " -- running the migration again after the restore")
    groups = sorted({g for g in (rec.request.group_of(j.name)
                                 for j in js.jobs)
                     if g is not None})
    return (head + "prepare each group again before its next launch (a "
            "launched group keeps its runs):\n"
            + block(prep_group_lines(groups, base=base)))


def _migrate_machine_record(rec: "_Records", said: List[str],
                            writes: "_Writes") -> None:
    """The calculation's copy of its machine's record, when an older
    molbuilder wrote it (`record.older_record`): its scheduler word as the
    block -- the kind, and each command by the name the kind gives it, run
    from PATH as before (`scheduler/kinds.toml`); and how a shell there
    enters its environment, written ``script_generation`` before
    2026-10-02, under its name now, ``env_init`` -- one block at two values
    refused by name.  Nothing for a copy that reads, or none.  Any other --
    a later molbuilder's, or one that does not read as this molbuilder's --
    is a file this migration does not translate, refused by name in its
    reader's words (:func:`_not_translated`), never left for a calculation
    called *current* (`job-contracts.md` § 6.1)."""
    from ..scheduler.kinds import KindError, kind
    from ..scheduler.record import (SCHEMA, Environment, calculation_record,
                                    older_record, write_environment)
    path = calculation_record(rec.base)
    if not path.is_file():
        return
    raw = _read_raw(path)
    if not older_record(raw):
        try:
            Environment.from_dict(raw)
        except (ValueError, TypeError, KeyError) as exc:
            raise _not_translated(path, exc) from None
        return
    word = raw.get("scheduler")
    try:
        k = kind(str(word))
    except KindError as exc:
        raise MigrateError(f"{path.name}: its scheduler {word!r} -- {exc}; "
                           f"nothing was written") from None
    raw["scheduler"] = {"kind": k.name, **dict(k.commands)}
    raw["schema"] = SCHEMA
    rules, renamed = {"2.10.1"}, []
    if "script_generation" in raw:
        old, new = raw.pop("script_generation"), raw.get("env_init")
        if new not in (None, {}) and new != old:
            raise _renamed_conflict("script_generation", old, "env_init",
                                    new, where=path.name,
                                    renamed="2026-10-02")
        raw["env_init"] = old
        rules.add("2026-10-02")
        renamed.append(f"{path.name}: script_generation -> env_init "
                       f"(2026-10-02: how a shell there enters its "
                       f"environment, under its name now; its values "
                       f"kept)")
    try:
        env = Environment.from_dict(raw)
    except (ValueError, TypeError, KeyError) as exc:
        raise _refused_rewrite(path, exc) from None
    writes.add(path, partial(write_environment, env, path), rules)
    said += [f"{path.name}: scheduler {word!r} -> {env.scheduler.said()} "
             f"(2.10.1: the kind and where its commands are; each run "
             f"from PATH, as before)"] + renamed


def _what_it_does_not_translate(base: Path, task) -> List[str]:
    """THE CALCULATION'S FILES THIS MIGRATION READS AND DOES NOT TRANSLATE --
    the copy of its structure it keeps beside it (through the codec), its
    composition record and its composed junction (`transport.compose`'s
    readers) -- each asked of its own reader before anything is written:
    one of a version this molbuilder does not read is refused by name, in
    its reader's words and its family's way on (:func:`_not_translated`);
    one that does not read otherwise, in its reader's words
    (:func:`_unreadable`) -- `job-contracts.md` § 6.1, `job-request.md`
    § 8.  A composed junction that does not read -- an older molbuilder's,
    one edited since prep, one whose sidecar does not parse -- is answered by
    the calculation's state, as its next prep answers it
    (:func:`_junction_by_state`): what is said of it is returned, a line,
    never a calculation called *current*; one a later molbuilder wrote is
    refused, its way on that molbuilder."""
    from ..persist import RecordUnreadable, SchemaMismatch
    from ..sidecars.molstruct import SCHEMA_SINCE, sidecar_path_for
    from ..structure_pair import MolstructVersionError
    from ..transport.compose import (JUNCTION_GEOMETRY, PROVENANCE_FILE,
                                     ComposeError, JunctionOfAnotherVersion,
                                     read_provenance, recorded_junction)
    from ..workingcopy_structure import StructureCodec
    from .rung import copy_of_another_version, structure_path
    copy = structure_path(task, base)
    if copy is not None and copy.parent == base:
        try:
            StructureCodec().load(copy)
        except MolstructVersionError as exc:
            raise _not_translated(sidecar_path_for(copy),
                                  copy_of_another_version(copy, exc)) from None
        except (OSError, ValueError) as exc:
            raise _unreadable(copy, exc) from None
    try:
        read_provenance(base)
    except SchemaMismatch as exc:
        raise _not_translated(base / PROVENANCE_FILE, exc) from None
    except RecordUnreadable as exc:
        raise _unreadable(base / PROVENANCE_FILE, exc) from None
    try:
        recorded_junction(base)
    except JunctionOfAnotherVersion as exc:
        side = sidecar_path_for(base / JUNCTION_GEOMETRY)
        if exc.later:
            raise _not_translated(side, exc) from None
        return _junction_by_state(
            base, side, f"{side.name}: composed before {SCHEMA_SINCE} "
            f"({exc.fact})", exc)
    except ComposeError as exc:
        path = base / JUNCTION_GEOMETRY
        return _junction_by_state(
            base, path, f"{path.name} does not read "
            f"({getattr(exc, 'fact', None) or exc})", exc)
    return []


def _junction_by_state(base: Path, path: Path, fact: str, exc) -> List[str]:
    """A COMPOSED JUNCTION THAT DOES NOT READ (``exc``, the junction's reader's
    refusal, ``fact`` it said of ``path`` without a way on), answered by the
    calculation's state as its next prep answers it -- the one composer of
    that answer, `transport.gather.no_usable_record` (`engines/transport.md`
    § 1.1): none of its stages launched, its next prep composes the
    junction again from its citation -- said, a line, nothing written; one
    launched, refused in the junction's words and the way back to a state
    before that launch, as prep refuses it.  A calculation whose records do
    not open as they stand -- rewritten by this migration -- has its state
    asked by the next prep: the rule is said."""
    from ..calculation import NotACalculation, open as open_calculation
    from ..persist import FileRefused
    from ..projects import find_projects_root
    from ..transport.gather import no_usable_record
    try:
        calc = open_calculation(base)
    except (NotACalculation, OSError, ValueError, FileRefused):
        return [f"{fact} -- left as it is: its next prep composes the "
                f"junction again while none of the calculation's stages is "
                f"launched, and refuses it, naming the way back, once one is"]
    refused = no_usable_record(calc, [str(exc)], root=find_projects_root(base),
                               afresh=True)
    if refused is not None:
        raise _not_translated(path, refused)
    return [f"{fact} -- none of its stages is launched, so its next prep "
            f"composes the junction again from its citation"]


@dataclass(frozen=True)
class _Rename:
    """One run's file renamed: ``old`` to ``new`` in its folder, every byte
    kept."""
    old: Path
    new: Path


def _runs_with_folders(base: Path) -> "Dict[Path, list]":
    """Every run of the calculation in ``base`` -- a stage's or a trial's
    attempt, a run of points with its root and each point's folder below
    it -- by its run's folder (`calcdirs.Where.run_folder`), each folder
    with its stage token, as its record places it (`calcdirs.where`);
    hidden folders are not walked."""
    import os
    from .. import calcdirs
    runs: Dict[Path, list] = {}
    for d, dirs, _files in os.walk(base):
        dirs[:] = sorted(x for x in dirs if not x.startswith("."))
        w = calcdirs.where(d)
        if w.stage and (w.what == calcdirs.ATTEMPT
                        or (w.what == calcdirs.POINT
                            and w.role == calcdirs.RUN)):
            runs.setdefault(w.run_folder or Path(d), []).append(
                (Path(d), w.stage))
    return runs


def _migrate_runs(base: Path) -> Tuple[List[str], List["_Rename"]]:
    """THE RUNS AN OLDER MOLBUILDER NAMED BY THE TRY (`runfiles.older_named`,
    before `runfiles.ONE_START_SINCE`), each file named once: ``<stem>-run0
    <role>`` as ``<stem><role>`` -- SIESTA's history as SIESTA names it, on
    the label alone, the name that run script pointed at the numbered file
    -- the start's session log ``<stem>.runwrap-<stamp>.log`` as
    ``<stem>.runwrap.log``, and a file an earlier migration kept beside its
    rewrite under the same rule: every byte kept, the old name said.
    Decided once per run, its root and its points' folders together: a run
    any folder of which started more than once (a ``-run1``, a second
    session log), whose job this machine holds and is going or cannot ask,
    any folder of which is not writable here, a new name a file already
    holds or two of its files would take, or a role this molbuilder does
    not name -- a kept copy's excepted -- is LEFT AS IT IS, whole, and said: it is not read
    (`job-request.md` § 8, its five reasons).  A run no job of this
    machine's holds is read as the copy it is.  Returns what is said and
    the renames, decided before any is made."""
    import os
    from .. import runfiles as _rf
    from ..joblist import going_of
    said: List[str] = []
    moves: List[_Rename] = []
    # THE FILES THIS MOLBUILDER WRITES -- the catalogue's own rows: an
    # older run's file is renamed onto one of them, an engine's file keeps
    # the name its engine gave it.
    known = set(_rf.roles(engines=False))
    for run, folders in _runs_with_folders(base).items():
        found = [(folder, stage, _rf.older_named(folder, stage))
                 for folder, stage in folders]
        found = [f for f in found if f[2]]
        if not found:
            continue
        rel = run.relative_to(base)
        stuck: List[str] = []
        for folder, _stage, older in found:
            # A KEPT FILE COUNTS: a copy an earlier migration kept of a
            # second try's file is a second start all the same.
            tries = sorted({o.tried for o in older if o.tried is not None})
            logs = [o for o in older if o.tried is None and o.kept is None]
            if tries not in ([], [0]) or len(logs) > 1:
                stuck.append(f"{folder.relative_to(base)} started more than "
                             f"once (tries {', '.join(map(str, tries)) or '0'}"
                             f", {len(logs)} session logs), and a run is one "
                             f"start since {_rf.ONE_START_SINCE}")
            elif not os.access(folder, os.W_OK):
                stuck.append(f"{folder.relative_to(base)} cannot be written "
                             f"here")
        going, _job, how = going_of(base, run)
        if going is not False:
            stuck.append(f"its job {'is still going' if going else how}; "
                         f"run the migration again once it has ended")
        run_moves: List[_Rename] = []
        lines: List[str] = []
        taken: set = set()
        for folder, stage, older in found if not stuck else ():
            names = []
            for o in older:
                # ONE CHECK: a file named on the stage is one of the
                # catalogue's own rows; SIESTA's history keeps the name SIESTA
                # gives it.  A KEPT COPY IS AN EARLIER MIGRATION'S OWN, of a
                # role this molbuilder may no longer write, and is named anew
                # every byte kept.
                if (o.kept is None and o.staged
                        and _rf.canonical_role(o.role)[0] not in known):
                    stuck.append(f"{o.path.name} names no file this "
                                 f"molbuilder writes")
                    continue
                new = o.path.with_name(o.anew(stage))
                # SIESTA'S NAME FOR ITS HISTORY, still pointing at the
                # numbered file where its run script stopped before its
                # exit: the rename takes its place.
                pointer = (new.is_symlink()
                           and new.resolve() == o.path.resolve())
                if (new.exists() or new.is_symlink()) and not pointer:
                    stuck.append(f"{new.name} is there beside "
                                 f"{o.path.name}")
                    continue
                if new in taken:
                    stuck.append(f"two of its files would be named "
                                 f"{new.name}")
                    continue
                taken.add(new)
                run_moves.append(_Rename(o.path, new))
                names.append(f"{o.path.name} -> {new.name}")
            lines.append(f"  {folder.relative_to(base)}: {', '.join(names)}")
        if stuck:
            said.append(f"{rel}: left as it is, and not read -- "
                        + "; ".join(stuck))
            continue
        moves += run_moves
        said += [f"{rel}: its files named anew ({_rf.ONE_START_SINCE}: a run "
                 f"is one start, its files named once -- on its stage's "
                 f"stem, SIESTA's history under SIESTA's own name; every "
                 f"byte kept):"] + lines
    return said, moves


def migrate_state(base) -> List[str]:
    """Rewrite the calculation in ``base`` -- every step in the module's
    docstring, each decided before any is written -- and return what
    changed, line by line.  Each old file rewritten
    is kept beside its new one, once (:func:`_kept_as`).

    No line when there is nothing to migrate -- the calculation is current
    (:data:`CURRENT`); raises :class:`MigrateError` when it cannot be
    migrated as it stands.
    """
    # RESOLVED ONCE: the runs' folders are placed as their records place
    # them (`calcdirs.where`), and every path said is said from here.
    base = Path(base).resolve()
    # EVERY RECORD READ ONCE, then EVERY DECISION BEFORE ANY WRITE: a
    # refusal of any step leaves the calculation as it was, never half
    # rewritten (`architecture.md` A16, migrate's rule).
    rec = _Records.read(base)
    said, writes, task = _migrate_records(rec)
    # THE TEMPLATE, never rewritten: one its door refuses is refused here,
    # nothing written -- its version was asked first (`_Records.read`).
    rec.template_for(task.label)
    _migrate_machine_record(rec, said, writes)
    j_said = _what_it_does_not_translate(base, task)
    r_said, moves = _migrate_runs(base)
    if not writes and not moves:
        # NOTHING TO MIGRATE is an answer, not a refusal -- a run left as it
        # is said all the same, and written down; so is a composed junction
        # its next prep composes again (:func:`_junction_by_state`).
        from . import ledger
        if j_said:
            ledger.record(base, "migrate", "a composed junction an older "
                          "molbuilder wrote, left for the next prep",
                          changes=j_said)
        if r_said:
            ledger.record(base, "migrate", "runs an older molbuilder named, "
                          "left as they are", changes=r_said)
        return j_said + r_said
    # A KEPT FILE IS NEVER WRITTEN OVER: it is the only copy of what the
    # file was before an earlier migration.
    # A NEW FILE -- the job request a split writes -- keeps nothing.
    kept = {path: _kept_as(path, rules)
            for path, (_write, rules) in writes.items()
            if path.exists()}
    held = [k for k in kept.values() if k.exists()]
    if held:
        raise MigrateError(
            f"{', '.join(str(p) for p in held)} already "
            f"{'holds' if len(held) == 1 else 'hold'} an earlier version -- "
            f"a kept file is never written over; nothing was written.  Move "
            f"{'it' if len(held) == 1 else 'them'} aside and run the "
            f"migration again.")
    # ONE PLAN, CARRIED OUT IN ITS ORDER (`jobset.planned.Plan`): each old
    # file kept, then its rewrite by its owner's writer; then each run's
    # file renamed, after every record is written -- a rename rewrites no
    # byte, so nothing is kept beside it: its old name is said, and the
    # ledger keeps it.
    from .planned import Plan
    plan = Plan()
    for path, (write, _rules) in writes.items():
        if path in kept:
            plan.bytes(kept[path], path.read_bytes())
        write(plan=plan)
    for m in moves:
        plan.move(m.old, m.new)
    # HOW FAR IT GOT, in the ledger, should a write stop it: what was
    # carried out before the write that failed, and that write.
    from . import ledger
    plan.carry_out_or_say(
        lambda decision, changes, **facts: ledger.record(
            base, "migrate", "a calculation an older molbuilder wrote, "
            f"rewritten -- {decision}", changes=said + changes, **facts),
        MigrationStopped,
        way_back="each file it had rewritten is kept beside it as it was, "
                 "its name ending in .pre- and a version, and the ledger "
                 "says where it stopped")
    said += [f"{path.relative_to(base)} kept as {kept[path].name}"
             for path in writes if path in kept]
    said += j_said + r_said
    ledger.record(base, "migrate", "a calculation an older molbuilder "
                  "wrote, rewritten -- each change with its reason",
                  changes=said)
    return said
