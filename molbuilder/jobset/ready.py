"""THE READY DOOR -- where a stage and its group stand between the
description and a run, and what a stage's first launch takes
(`job-system.md`, *The task*; `architecture.md` § 3.2).

**A stage is described, prepared or launched**, each answered here from the
doors that already decide it.  **Described** -- not prepared: preparable.
**Prepared**, never launched: **ready to launch** when what its first
launch takes is there, else **waits for** what it names -- the door that
decides what it takes, the same one launch asks: an independent stage's
continuation (the stage before it, its newest run finished); a linked
kind's rung that takes inputs, the gather its pair names (:func:`gather_of`
-- a transport rung's, its three gates); any other linked stage nothing
from another stage (a SIESTA vibration's one run,
`engines/vibration-siesta-run.md`).  **Launched**: the run doors answer.
Nothing here decides a second way, and nothing is written but a run's end,
once, through the run door (`runs.concluded`).

**A group** is the stages one number holds (`engines/stages.md` § 2),
matched to what is prepared by its members, never its number: prepared as
described when every member's job holds exactly those members.

Readers: `prep task`'s groups and offer, `launch task`'s gate and offer,
`status`'s rows and next step, Task setup's Prep and its group tabs, and
`molbuilder jobs` (a sequence's groups, :func:`sequence_sent`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..identity import TASK
from ..runrecord import RunRef


#: The wait of a stage prepared to continue from a stage the description no
#: longer holds (:attr:`Readiness.blocked`): its prep is its way on, said
#: with its line wherever its group's step is (`runstatus._steps`).
SOURCE_REMOVED = "removed"
#: The wait of a stage an older molbuilder prepared
#: (`Calculation.older_prep`): launch refuses what that prep wrote, so its
#: prep is its way on too.
PREPARED_BEFORE = "prepared before"
#: THE WAITS ONLY A STAGE'S OWN PREP CLEARS, said with that prep's line.
ITS_PREP_CLEARS = (SOURCE_REMOVED, PREPARED_BEFORE)


def ready_words(prepared_by=None) -> str:
    """A stage ready to launch, in words, and who prepared it where another
    molbuilder did (`job-system.md` § 6.0)."""
    return ("ready to launch"
            + (f" (prepared by {prepared_by})" if prepared_by else ""))


@dataclass
class Readiness:
    """One stage's answer.  ``ready`` is the question its state asks: a
    stage not prepared, whether it can be prepared now; one prepared and
    never launched, whether it can be launched now -- with what it takes,
    or ``why`` it waits."""
    stage: str
    group: Optional[int] = None
    prepared: bool = False
    launched: bool = False
    ready: bool = False
    #: What it takes, one line each: for a stage not prepared, what its
    #: first launch will take, said before any run is read; for one
    #: prepared, what its launch would take now -- a stage that builds on
    #: no run said so (`runrecord.no_run_said`).  ``[]`` while it waits.
    takes: List[str] = field(default_factory=list)
    #: The refusal of the door that decides what it takes -- what it waits
    #: for, and what to do.
    why: Optional[str] = None
    #: Which wait ``why`` is, for a stage prepared and not ready to launch
    #: (`job-system.md`, *The task*): ``"waits"`` -- a run it builds on is
    #: not there yet; ``"removed"`` -- it was prepared to continue from a
    #: stage the description no longer holds, and its own prep, which takes
    #: what it continues from now, is its way on (:data:`SOURCE_REMOVED`);
    #: ``"unreadable"`` -- its launch record does not read.  ``None``
    #: otherwise.
    blocked: Optional[str] = None
    #: The members of the job it is prepared in (`Job.members`, or itself
    #: alone) -- ``None`` when not prepared.
    job_members: Optional[List[str]] = None
    #: A stage prepared and never launched by ANOTHER molbuilder, in words
    #: (``molbuilder 2.17.1``), said beside its state -- ``None`` when this
    #: one prepared it.
    prepared_by: Optional[str] = None
    #: CHANGED SINCE PREPARED (`job-system.md`, *The task*): each value its
    #: records give now otherwise than its prep recorded, ``name: was →
    #: now`` (`prepared_with.changes`) -- ``[]`` when none does, and for a
    #: stage not prepared.
    changed: list = field(default_factory=list)      # `prepared_with.Difference`
    #: Prepared, and its records cannot be compared now -- why, in the
    #: refusing reader's words (`prepared_with.Comparison.uncompared`):
    #: said, never a wait.
    uncompared: Optional[str] = None
    #: Prepared, and the job request groups it otherwise now -- in words,
    #: with the prep that takes the new grouping (:func:`regrouped`): said,
    #: never a wait; it launches in the job prep formed.
    regrouped: Optional[str] = None

    @property
    def state(self) -> str:
        """``described`` / ``prepared`` / ``launched`` -- the word `status`
        shows for a stage the run doors do not answer."""
        return ("launched" if self.launched else
                "prepared" if self.prepared else "described")

    @property
    def notes(self) -> List[str]:
        """WHAT ITS RECORDS SAY AGAINST ITS PREP, each a note beside its
        state, never a wait (`job-system.md`, *Changed since prepared*):
        what changed since, or what was not compared and why; and the job
        request's other grouping.
        A stage prepared and never launched goes as it was prepared."""
        from .commands import reason_of
        from .prepared_with import changed_note
        out = []
        if self.changed:
            out.append(changed_note(self.changed, launched=self.launched))
        if self.uncompared:
            out.append(reason_of(self.uncompared))
        if self.regrouped:
            out.append(reason_of(self.regrouped))
        return out

    @property
    def detail(self) -> str:
        """One line beside the state: what a ready stage takes, the first
        line of what one waiting waits for -- and its notes after."""
        from .commands import reason_of, with_notes
        if self.launched:
            # A LAUNCHED STAGE SAYS ITS NOTES (`job-system.md`, *The task*,
            # the launched row): its runs computed what was prepared.
            return "; ".join(self.notes)
        first = reason_of(self.why or "")
        if self.prepared:
            if not self.ready:
                return ({"unreadable": "its launch record does not read: ",
                         }.get(self.blocked, "waits for: ")
                        + with_notes(first, self.notes))
            return with_notes(ready_words(self.prepared_by)
                              + " -- " + "; ".join(self.takes),
                              self.notes)
        if not self.ready:
            return "waits before it can be prepared: " + first
        return "; ".join(self.takes)


@dataclass
class GroupAnswer:
    """One group: its number, its members in ladder order, each member's
    answer, and where the group stands -- a group of the job request
    (:func:`groups`, what prep and Task setup form), or ``formed``, a job
    prep formed, as the plan records it (:func:`formed_groups`, what launch
    sends and `status` shows)."""
    number: int
    members: List[str]
    answers: List[Readiness]
    #: A JOB PREP FORMED (`model.JobSet.groups`): its members are its job's,
    #: whatever the job request says now -- said as a note
    #: (:attr:`regrouped`), never a change of what launch sends.
    formed: bool = False
    #: ITS MEMBERS CHANGED: a launched group's -- a stage put into it, or
    #: one launched with it taken out (:func:`launched_without`), in the
    #: rule's own words and way on (:func:`joined_launched`) -- or a job prep
    #: formed, launched or not, holding a stage the description no longer
    #: holds (:func:`left_the_description`); ``None`` otherwise.  Such a
    #: group is offered by no verb (`job-system.md`, *The task*).
    members_changed: Optional[str] = None
    #: A SEQUENCE STILL GOING HOLDS IT -- ``(its job, the group before it in
    #: the job or None, the job's state in words)``, :func:`held_by_sequence`'s
    #: answer, asked of a group every member of which is prepared -- or
    #: ``None``.  That job's to launch: no verb prepares or launches it
    #: meanwhile (`job-system.md` § 6.0, R-P23, R-L45).
    held: Optional[tuple] = None
    #: THE GROUPS ITS PREP NAMES -- it, and every group a member of its
    #: prepared job is in now, wherever that job's members are no longer one
    #: group (`group.formed_again`; R-P6).
    prep_with: List[int] = field(default_factory=list)

    @property
    def launched(self) -> bool:
        """A member was launched -- a run of it has a launch record, read
        or not (`job-system.md`, *The states*): the group's job is fixed.
        A member whose record does not read is its own row, *unreadable*."""
        return any(a.launched or a.blocked == "unreadable"
                   for a in self.answers)

    @property
    def prepared(self) -> bool:
        """Every member prepared, each in the one job these members make --
        matched by membership (`engines/stages.md` § 2)."""
        from .group import same_members
        return all(a.prepared and same_members(a.job_members, self.members)
                   for a in self.answers)

    @property
    def needs_prep(self) -> bool:
        """IT NEEDS A PREP, as `prep task` offers one: a member not prepared
        in the one job these members make (:attr:`prepared`), or -- never
        launched -- a value changed since its prep
        (`job-system.md`, *Changed since prepared*: nothing ran, so it is
        prepared again).  A launched group changed since its prep is not
        among them: its way on is its next step's (`runstatus._steps`).  And a
        member whose wait only its own prep clears (:data:`ITS_PREP_CLEARS`:
        prepared to continue from a stage since removed, or by an older
        molbuilder, `Calculation.older_prep` -- a stage never launched; a
        launched one's way on is its next step's).  The one answer `prep
        task` offers by (:func:`prep_offer`) and a group's lines on Task setup
        lead with its prep by."""
        return (not self.prepared
                or bool(self.since_prepared and not self.launched)
                or any(a.blocked in ITS_PREP_CLEARS for a in self.answers))

    @property
    def no_verb_takes(self) -> bool:
        """NO VERB TAKES IT as it stands: its members changed
        (:attr:`members_changed` -- a launched group's, or a job prep formed
        holding a stage the description no longer holds), or a sequence
        still going holds it (:attr:`held`) -- its way on is its own
        (`job-system.md`, *The next step*)."""
        return self.members_changed is not None or self.held is not None

    @property
    def changed(self) -> bool:
        """A member was prepared in a job these members no longer make: its
        prep forms the group again (`web/task-setup.md` § 11).  Never so for
        a job prep formed, whose members are its job's."""
        from .group import same_members
        return not self.launched and any(
            a.prepared and not same_members(a.job_members, self.members)
            for a in self.answers)

    @property
    def uncompared(self) -> Optional[str]:
        """A member whose records cannot be compared with its prep now --
        its first such member's words (:attr:`Readiness.uncompared`) -- or
        ``None``: said, never a wait."""
        return next((a.uncompared for a in self.answers if a.uncompared),
                    None)

    @property
    def regrouped(self) -> Optional[str]:
        """A job prep formed that the job request groups otherwise now --
        its first member's note (:attr:`Readiness.regrouped`) -- or
        ``None``."""
        return next((a.regrouped for a in self.answers if a.regrouped), None)

    @property
    def preparable(self) -> bool:
        """It may be prepared now: every member preparable, and no sequence
        still going holding it -- a launched member prepared again for its
        job request (`execution/job-request.md` § 5)."""
        return (not self.no_verb_takes
                and all(a.prepared or a.ready for a in self.answers))

    @property
    def since_prepared(self) -> list:
        """CHANGED SINCE PREPARED: each value that differs, by member --
        ``tight: mesh_cutoff: 300 → 400`` (:attr:`Readiness.changed`), each
        keeping what it is of (`prepared_with.Difference.kind`)."""
        from .prepared_with import Difference
        return [Difference(d.kind, f"{a.stage}: {d.said}")
                for a in self.answers for d in a.changed]

    @property
    def prepared_by(self) -> Optional[str]:
        """Another molbuilder that prepared a member, in words, or ``None``
        (:attr:`Readiness.prepared_by`)."""
        return next((a.prepared_by for a in self.answers if a.prepared_by),
                    None)

    @property
    def launchable(self) -> bool:
        """A launch that names no group may send it now, its first:
        prepared as described, never launched, no sequence holding it, and
        each member ready -- what it takes there.  A launch
        sends what prep wrote, named or not: a member changed since its
        prep is said beside the launch, never a reason to pass it by
        (`job-system.md`, *Changed since prepared*)."""
        return (self.prepared and not self.launched and self.held is None
                and all(a.ready for a in self.answers))

    @property
    def why(self) -> Optional[str]:
        """What it waits for: its members changed (:attr:`members_changed`),
        or the sequence holding it, else the first member's refusal."""
        return (self.members_changed
                or (held_why(self.number, self.held) if self.held else None)
                or next((a.why for a in self.answers if a.why), None))

    @property
    def said(self) -> str:
        """Where it stands, by its state's name in the diagram
        (`job-system.md`, *The task*) -- the words every verb and surface
        shows it in."""
        # A JOB PREP FORMED whose members changed holds a stage removed
        # (:func:`left_the_description`); a group of the job request's, a
        # launched one regrouped (:func:`joined_launched`).
        return ("its job holds a stage removed"
                if self.members_changed and self.formed else
                "launched, its members changed" if self.members_changed else
                "prepared, grouped otherwise now" if self.changed else
                f"goes in job {self.held[0].id} -- "
                + (f"after group {self.held[1]}" if self.held[1] is not None
                   else "its first group") if self.held else
                "launched, its members fixed" if self.launched else
                "prepared, never launched" if self.prepared else
                "not prepared")


def held_why(number: int, held: tuple, *, launching: bool = False) -> str:
    """Why group ``number`` is not prepared -- or, ``launching``, not
    launched -- while the sequence ``held`` (:func:`held_by_sequence`'s
    answer) is going, and the way on: the one sentence prep refuses with
    and the group answer says (R-P23), and launch refuses with (R-L45) --
    where the group goes, what the act would do, and the stop, its command
    on a line of its own under the sentence (`job-system.md` § 5.3, *one
    command a line*)."""
    from ..identity import jobs_as_typed
    from .commands import block
    job, after, state = held
    goes = (f"group {number} goes in job {job.id} -- a sequence of groups "
            f"still going ({state}) launches it "
            + (f"after group {after}" if after is not None else "first"))
    act = (".  Launch it alone or in another sequence" if launching else
           ", with the files it was prepared with, and preparing it again "
           "would rewrite them under the job.  Prepare it")
    return (goes + act + " once that job has ended, or stop the job "
            "first:\n" + block([jobs_as_typed("stop", job.id)]))


def held_by_sequence(calc, number: int, *, members=None, asked=None
                     ) -> Optional[Tuple[object, Optional[int], str]]:
    """THE ONE ANSWER to *does a sequence still going hold group ``number``*
    (`job-system.md` § 6.0, *A sequence of groups*): ``(its job, the group
    before it in the job -- ``None`` for the job's first --, the job's state
    in words)`` for a job launched from this machine whose sequence names
    the group's stages, which is GOING, and which has not launched the
    group yet -- neither on its address nor by the group's own runs, whose
    launch records name the sequence that sent them (`run.json`'s
    ``sequence``: in that very queue job, or run here after it went); a job
    this machine cannot ask about holds nothing.  ``None`` otherwise.
    Asked by the next step, by every launch and prep of a group, and by the
    bare launch's offer.  ``members`` the group's stages: a job prep formed
    -- launch's, `status`'s -- by the plan's; else the job request's
    group ``number``, a prep's."""
    from ..joblist import Asked, Job, every, is_going
    from .group import same_members
    base = Path(calc.base)
    stages = (list(members) if members is not None
              else calc.request.members(number)
              if calc.request is not None else [])
    asked = asked if asked is not None else Asked()
    for job in every():
        if (not isinstance(job, Job) or job.sequence is None
                or Path(job.calculation) != base.resolve()):
            continue
        groups = job.sequence["groups"]
        at = next((i for i, g in enumerate(groups)
                   if same_members(g["stages"], stages)), None)
        if at is None or sequence_sent(calc, stages, job) is not None:
            continue
        going, said = is_going(job, asked)
        if going is not True:
            continue
        return (job, groups[at - 1]["number"] if at else None, said)
    return None


def sequence_sent(calc, stages, job) -> Optional[Dict[str, Path]]:
    """THE ONE ANSWER to *has the sequence job ``job`` sent ``stages``*, with
    its evidence -- asked by :func:`held_by_sequence` and by `molbuilder
    jobs` (`runstatus.job_members`): ``{}`` on its address (a stage among the
    job's members); ``{stage: run}`` by the stages' own runs, whose launch
    records name the sequence that sent them (:func:`_sent_runs`); ``None``
    not sent.  ``calc`` ``None`` -- the job's calculation moved, gone or not
    read -- leaves the address the one evidence."""
    from ..identity import stage_key
    if {stage_key(s) for s in stages} & {stage_key(m) for m in job.members}:
        return {}
    return (_sent_runs(calc, stages, job) or None) if calc is not None \
        else None


def _sent_runs(calc, stages, job) -> Dict[str, Path]:
    """THE RUNS the sequence job ``job`` sent of ``stages`` -- ``{stage:
    run}``, each member's newest launched run whose launch record names that
    sequence, and that job by its id (a queue job) or launched after it went
    (a walk run here); a record that does not read is no evidence."""
    from ..runrecord import LaunchRecordError, launch_record, stamp_time
    from .materialize import launched_run
    went = stamp_time(job.launched_at)
    out: Dict[str, Path] = {}
    for st in stages:
        row = calc.job(st)
        if row is None:
            continue
        try:
            run = launched_run(calc, row)
            rec = launch_record(run) if run is not None else None
        except LaunchRecordError:
            continue
        if not rec or rec.get("sequence") != job.sequence["name"]:
            continue
        if job.how == "queue":
            sent = str(rec.get("job_id")) == str(job.job_id)
        else:
            at = stamp_time(rec.get("launched_at"))
            sent = at is not None and went is not None and at >= went
        if sent:
            out[st] = run
    return out


def launched_stage(calc) -> Optional[str]:
    """The first of the description's stages, in its order, that has been
    launched (`materialize.ever_launched`, the one rule) -- or ``None``;
    ``calc`` the calculation as the verb read it (A16).  A launch record
    that does not read raises
    :class:`~molbuilder.runrecord.LaunchRecordError`, in its reader's
    words."""
    from .materialize import ever_launched
    if calc.jobset is None:
        return None
    for st in calc.task.stages:
        job = calc.job(st.name)
        if job is not None and ever_launched(calc, job):
            return st.name
    return None


def launched_without(calc, number: int
                     ) -> Optional[Tuple[str, List[str], List[str]]]:
    """``(launched, joined, left)`` -- a stage of group ``number`` that was
    launched, the stages the group holds now that it was launched without,
    and the stages it was launched with that the group holds no longer --
    or ``None``.  A launched group's members are fixed (`job-system.md`,
    *The task*; `execution/job-request.md` § 5).  A launch record that does
    not read raises, as the one door does (`materialize.ever_launched`)."""
    from ..identity import stage_key
    from .group import members_of
    from .materialize import ever_launched
    held = calc.request.members(number)
    for m in held:
        job = calc.job(m)
        if job is None or not ever_launched(calc, job):
            continue
        had = members_of(job)
        joined = [h for h in held if not any(
            stage_key(h) == stage_key(x) for x in had)]
        left = [x for x in had if not any(
            stage_key(x) == stage_key(h) for h in held)]
        if joined or left:
            return m, joined, left
    return None


def joined_launched(calc, number: int, launched: str,
                    joined: List[str], left: List[str]) -> str:
    """The way on for a launched group whose members changed -- the one
    composer every verb and surface says it in (`job-system.md`, *The
    task*): a stage put into it, a group of its own; a stage taken out of
    it, put back beside the one launched with it; the one launched,
    launched again alone; or the group formed anew from the state saved
    before its first launch."""
    from ..runfiles import JOB_REQUEST_FILE
    from .commands import block, launch_lines, redo_launched

    def said(names):
        return ", ".join(f"`{h}`" for h in names)
    what, ways = [], []
    if joined:
        one = len(joined) == 1
        what.append(f"group {number} holds {said(joined)} beside "
                    f"`{launched}`, which was launched without "
                    f"{'it' if one else 'them'}")
        ways.append(f"give {said(joined)} a group of "
                    f"{'its' if one else 'their'} own (Task setup, or "
                    f"{JOB_REQUEST_FILE})")
    if left:
        one = len(left) == 1
        what.append(f"`{launched}` was launched in one job with "
                    f"{said(left)}, and group {number} now holds "
                    f"`{launched}` without {'it' if one else 'them'}")
        # A STAGE TAKEN OUT OF THE DESCRIPTION goes back through it: the
        # job request holds no stage the description does not.
        ways.append(f"put {said(left)} back beside `{launched}` in one "
                    f"group (Task setup)")
    return ("; ".join(what) + " -- a launched group's members are fixed: "
            + " and ".join(ways) + "; or launch "
            f"`{launched}` again alone --\n"
            + block(launch_lines(TASK, launched, base=calc.base))
            + "\n  or, to form the group anew, "
            + redo_launched(launched, calc=calc))


def changed_after_run(calc) -> List[str]:
    """WHAT THE DESCRIPTION MEANS FOR WHAT HAS RUN, a sentence each --
    said, never a refusal (`web/task-setup.md` § 8; the user, 2026-12-08:
    "just be explicit to user that what could broken"): Save writes the
    description, and the page says this before the click and after it.
    ``calc`` is the calculation as Save would leave it: the folder's plan,
    the description and job request as sent.

    Of each stage that has run (launched, or copied in,
    `materialize.ever_launched`): **taken out of the description** -- its
    folder and runs stay, nothing continues from it; **changed in what it
    computes**, by the one comparison `status` makes against what its prep
    recorded (`prepared_with.changes`) -- its runs stay as they ran, prep
    does not prepare it again as described now (a stage's runs are of one
    calculation, `job-system.md`, *Changed since prepared*), each stage
    not launched that builds on it (`ladder.upstream_of`) takes its runs
    as they ran, and the ways to compute it as described
    (`commands.ways_to_compute`); **its run
    card alone**, the prep that takes it, its runs kept.  And each group
    that ran whose members the job request changes, in the group rule's
    words (:func:`joined_launched`).  A launch record that does not read
    raises, as the one door does."""
    from ..identity import stage_key
    from .commands import block, prep_of, ways_to_compute
    from .ladder import upstream_of
    from .materialize import ever_launched
    from .prepared_with import POINTS, RUN_CARD, changes
    if calc.jobset is None:
        return []
    task = calc.task

    def named(names) -> str:
        return " and ".join(f"`{n}`" for n in names)
    ran = [job for job in calc.jobset.jobs if ever_launched(calc, job)]
    ran_keys = {stage_key(job.name) for job in ran}
    out: List[str] = []
    for job in ran:
        stage = job.name
        if not task.holds(stage):
            out.append(
                f"`{stage}` has run, and the description no longer holds "
                f"it: its folder and runs stay as they are, nothing "
                f"continues from it, and the results read the stages the "
                f"description holds -- described again, it is what its "
                f"files say.")
            continue
        compared = changes(calc, stage)
        if compared.uncompared is not None:
            out.append(f"`{stage}` has run, and is {compared.uncompared}.")
            continue
        computes = [d for d in compared.differences if d.kind != RUN_CARD]
        if not computes:
            if compared.differences:
                again = prep_of([stage], calc=calc)
                out.append(
                    f"`{stage}` has run, and its run card is changed -- "
                    + "; ".join(d.said for d in compared.differences)
                    + ".  Prepared again, its next launch runs the new "
                      "card, its runs kept"
                    + (" --\n" + block(again) if again else "."))
            continue
        moved = any(d.kind == POINTS for d in computes)
        below = [st.name for st in task.stages
                 if stage_key(st.name) not in ran_keys
                 and any(stage_key(u) == stage_key(stage) for u in
                         upstream_of(task, st.name, calc.template_text))]
        said = (f"`{stage}` has run, and the description now gives it "
                f"otherwise -- " + "; ".join(d.said for d in computes)
                + f".  Its runs stay as they ran: launch sends it as "
                  f"prepared, and `status` and the results read its runs "
                  f"as they ran.  Prep does not prepare `{stage}` again as "
                  f"described now: a stage's runs are of one calculation.")
        if below:
            one = len(below) == 1
            said += (f"  {named(below)}, not launched, "
                     f"{'takes' if one else 'take'} `{stage}`'s runs as "
                     f"they ran"
                     + (f"; where they hold no point asked for, "
                        f"{'its' if one else 'their'} launch refuses"
                        if moved else "") + ".")
        out.append(said + "  To compute it as described now: "
                   + ways_to_compute(stage, calc=calc, points=moved))
    if calc.request is not None:
        for number in calc.request.numbers:
            hit = launched_without(calc, number)
            # A MEMBER TAKEN OUT OF THE DESCRIPTION is said above, once.
            if hit and (hit[1] or any(calc.request.group_of(x) is not None
                                      for x in hit[2])):
                out.append(joined_launched(calc, number, *hit))
    return out


def ran_in_group(calc, stage: str) -> str:
    """What a group given here means for ``stage``, which has run -- said
    beside its group where the groups are edited, never a refusal
    (`web/task-setup.md` § 5): launch sends the job it ran in as it ran,
    and prep forms that job with no other member (:func:`joined_launched`,
    whose way on `status` and Save's answer say whole)."""
    job = calc.job(stage)
    n = job.group if job is not None else calc.request.group_of(stage)
    return (f"`{stage}` has run in group {n}'s job: launch sends that job "
            f"as it ran, whatever group it is given here, and prep forms "
            f"it with no other member")


def joins_ran_group(calc, ran: str, stage: str) -> str:
    """What putting ``stage`` in the group of ``ran``, the row above it,
    which has run, means -- said beside its group where the groups are
    edited, never a refusal (`web/task-setup.md` § 5): prep forms no job
    that ran with another member (:func:`joined_launched`), so it is not
    prepared there; a group of its own prepares it."""
    job = calc.job(ran)
    n = job.group if job is not None else calc.request.group_of(ran)
    return (f"`{ran}` above has run in group {n}'s job, without `{stage}`: "
            f"put in its group, `{stage}` is not prepared -- prep forms no "
            f"job that ran with another member; a group of its own "
            f"prepares it")


def regrouped(calc, stage: str) -> Optional[str]:
    """THE JOB REQUEST'S OTHER GROUPING of ``stage``'s prepared job, a note
    (`job-system.md`, *Changed since prepared*) -- the job prep formed it
    in, the group the job request gives it now, that it launches as
    prepared, and the prep that takes the new grouping, every group it
    needs named (`commands.prep_of`) -- or, its members the same, the
    job request numbering it otherwise now (the user, 2026-12-07: "Say it
    beside the job"): the number it launches as, and the prep that takes
    the new one.  ``None`` where the job request groups and numbers it as
    prep did, or holds it no longer.  Never a wait: the job prep formed is
    what launch sends (`job-system.md` § 3).  A launched job's members are
    fixed, so for one the way to the new grouping is the one rule's
    (:func:`joined_launched`)."""
    from ..identity import stage_key
    from ..runrecord import LaunchRecordError
    from .commands import block, prep_of
    from .group import formed_again, members_of, same_members
    jobset = calc.jobset
    if calc.request is None:
        # A JOB REQUEST THAT DOES NOT READ compares nothing -- said once,
        # as the stage's comparison (`prepared_with.changes`).
        return None
    g = calc.request.group_of(stage)
    job = jobset.job(stage)
    if g is None or job is None or job.an_older_prep:
        # AN OLDER MOLBUILDER'S PREP states no group of its own: its answer
        # is its prep again (:func:`readiness`).
        return None
    members = calc.request.members(g)
    had = members_of(job)
    if same_members(had, members):
        if job.group == g:
            return None
        return (f"`{stage}` was prepared as group {job.group}, and the job "
                f"request numbers it {g} now -- it launches as group "
                f"{job.group}; preparing it again takes that number --\n"
                + block(prep_of([stage], calc=calc)))
    others = [m for m in had if stage_key(m) != stage_key(stage)]
    was = (f"in one job with {', '.join(f'`{m}`' for m in others)}"
           if others else "as a job of its own")
    said = (f"`{stage}` was prepared {was}, and the job request's group "
            f"{g} is {', '.join(f'`{m}`' for m in members)} now -- it "
            f"launches as prepared")
    for n in formed_again(calc.request, jobset.jobs, [g]):
        try:
            hit = launched_without(calc, n)
        except LaunchRecordError as exc:
            return said + f"; {exc}"
        if hit:
            return said + "; " + joined_launched(calc, n, *hit)
    return (said + "; preparing it again takes the new grouping --\n"
            + block(prep_of([stage], calc=calc)))


def gather_of(task):
    """``(calc, stage) -> gathered`` -- the gather that takes a linked
    kind's rung's inputs at its first launch, the part its pair names in the
    kind table (``gather``), resolved here, the floor that asks -- or
    ``None`` for a ladder whose rungs take no inputs (`jobset.ladder.
    inputs_of`)."""
    from ..kind_table import part_of
    return part_of(str(task.calculation), str(task.engine), "gather")


def first_launch_takes(calc, stage: str, *,
                       from_attempt: Optional[str] = None,
                       cold: bool = False):
    """``(continuation, gather, refusal)`` -- what ``stage``'s first launch
    takes (`job-system.md` § 6.0, step 1), from the one door per kind, read
    now, every kind's refusal with it: a rung's gather where its pair names
    one (:func:`gather_of` -- a transport rung's, the three gates,
    `engines/transport.md` § 6.1), each point its own for a rung that runs
    per point -- its inputs its kind's, never named; a SIESTA
    vibration's first stage nothing -- its calls build on each other inside
    the run (`engines/vibration-siesta-run.md`), ``cold`` and ``from_attempt``
    refused by the one door (`continuation.cannot_be_named`); a stage that
    continues from another -- an independent stage, the stage before it; a
    displacement sweep's later stage, the first -- that stage's newest run,
    which must have finished, ``from_attempt`` a run named, ``cold`` none.  The
    continuation carries what it would take: a run's files (the pair's rule,
    `materialize.continuation_files`); a run of points, the points its kind
    carries, done there (`continuation.carried_points`) -- so a run holding
    none is refused here, before anything is sent; a stage not prepared,
    nothing yet -- what it takes is its prep's to list.  ``calc`` is the
    calculation as the verb read it (A16): every question about another stage
    -- prepared, its newest run, its job -- is its plan's, the whole plan,
    never a set narrowed to what one launch sends."""
    import dataclasses
    from .continuation import continuation_answer
    from .materialize import continuation_files
    from .errors import PrepError, user_error_as_prep
    base, task = Path(calc.base), calc.task
    gather_sources = gather_of(task)
    if gather_sources is not None:
        # ITS INPUTS ARE ITS KIND'S, never named: `--from` / `--cold`
        # refused by the one door, as a swept rung's are -- but a rung of
        # points of a calculation that reuses a finished one, whose first
        # launch takes that calculation's points over: `--cold` takes none
        # (`engines/transport-reuse.md`).
        from .continuation import cannot_be_named
        from .points import rung_points_of
        why = (None if cold and not from_attempt and task.reuses
               and rung_points_of(calc, stage)
               else cannot_be_named(calc, stage, from_attempt, cold))
        if why:
            return None, None, why
        try:
            # THE REFUSALS THE GATHER SAYS, translated as prep translates.
            with user_error_as_prep():
                got = gather_sources(calc, stage)
        except PrepError as exc:
            return None, None, str(exc)
        return None, got, None
    cont, refused = continuation_answer(calc, stage,
                                        from_attempt=from_attempt, cold=cold)
    if refused:
        return None, None, refused
    if cont is None:
        # FROM NOTHING.
        return None, None, None
    if calc.job(stage) is None:
        # NOT PREPARED: the run it continues from is the answer now; what it
        # would take from it is its prep's to list.
        return cont, None, None
    from .points import carried_of, rung_points_of
    if rung_points_of(calc, stage):
        # A RUN OF POINTS CARRIES POINTS -- each its kind takes over, done
        # in the run it continues from (`runs-of-points.md` § 3, op. 3).
        from .commands import block, launch_lines
        from .continuation import carried_points
        took = carried_points(calc, stage, cont)
        if not took:
            # THE WAYS ON, each typed out: an earlier run of that stage
            # that has them done, or the calculation's structure.
            from .continuation import earlier_run
            other = earlier_run(
                base, calc.home(cont.stage).dir,
                base / cont.source,
                lambda a: bool(carried_points(calc, stage, dataclasses.replace(
                    cont, source=str(RunRef.at(base, a))))))
            words = ", ".join(pt.words() for pt in carried_of(calc, stage))
            return None, None, (
                f"`{stage}` takes {words} over from the run it continues "
                f"from, and {cont.source} holds none of it done -- "
                + (f"take it from a run of `{cont.stage}` that has --\n"
                   + block(launch_lines(TASK, stage, base=base,
                                        typed=(("--from", other),)))
                   + "\nor " if other else "")
                + f"start `{stage}` from the calculation's structure, "
                f"computing it itself --\n"
                + block(launch_lines(TASK, stage, base=base,
                                     typed=(("--cold", True),)))
                + "\n")
        # WHAT IT WOULD TAKE OVER, in the points' own words
        # (`Continuation.line`).
        return (dataclasses.replace(cont, carries=tuple(
            pt.words() for _p, pt in took), points=True), None, None)
    try:
        names = continuation_files(calc, stage, cont.source,
                                   named=not cont.by_default)
    except ValueError as exc:
        return None, None, str(exc)
    return (dataclasses.replace(cont, carries=tuple(
        n for n in names if (base / cont.source / n).is_file())), None, None)


def at_launch(calc, stage: str) -> List[dict]:
    """What ``stage``'s first launch will take, said before any run is read
    (`job-system.md` § 5.0, *a preview*; § 5.4, the composer of these
    words) -- ``[{"from", "files", "line"}]``, never empty: a rung that
    takes inputs one per stage upstream, its files by its pair's
    (`ladder.inputs_of` -- a transport rung's, the ladder's DAG), *at
    launch: takes <files> from <stage>'s newest run, which must have
    finished*; a stage that continues from another, *at launch: continues
    from <stage>'s newest run, which must have finished*, then what it
    would take -- an independent stage its restart files, by the pair's
    rule the launch copies by (`model.warm_carry`) once both stages are
    prepared in the calculation's plan, ``calc`` as the verb read it (A16):
    *: would copy H2.XV, H2.DM*; ``files`` ``None`` before, *its restart
    files*; a run of points, the points its
    kind carries (`points.PointsOf.carried`: a displacement sweep's later
    stage, the first stage's relaxation; a *Refine Raman* stage, its force
    constants too): *: would take over the relaxation*; a stage that builds on no run, *at launch: continues from
    no run -- the calculation's structure* (`runrecord.no_run_said`),
    ``from`` ``None``."""
    from .continuation import source_stage
    from .ladder import inputs_by_upstream
    task = calc.task
    by = inputs_by_upstream(task, stage)
    if by:
        return [{"from": up, "files": fns,
                 "line": f"at launch: takes {', '.join(fns)} from "
                         f"`{up}`'s newest run, which must have finished"}
                for up, fns in by.items()]
    from ..runrecord import CONTINUES_FROM, no_run_said, took_over_said
    prev = source_stage(calc, stage)
    if prev is None:
        return [{"from": None, "files": None,
                 "line": f"at launch: {CONTINUES_FROM} {no_run_said(False)}"}]
    continues = (f"at launch: {CONTINUES_FROM} `{prev}`'s newest run, which "
                 f"must have finished")
    from .points import carried_of, points_of
    if points_of(task) is not None:
        # A RUN OF POINTS CARRIES POINTS -- named once its prep has listed
        # them, else said as the run it continues from.
        took = [pt.words() for pt in carried_of(calc, stage)]
        return [{"from": prev, "files": took,
                 "line": continues + (": " + took_over_said(took, would=True)
                                      if took else "")}]
    from .model import warm_carry
    # BOTH STAGES PREPARED, the pair's rule names the files: a file the rule
    # takes only between stages that share a setting (an optimizer's
    # history) is known only then -- else *its restart files*.
    job, prev_job = calc.job(stage), calc.job(prev)
    files = (warm_carry(job, prev_job)
             if job is not None and prev_job is not None and job.warm
             else None)
    return [{"from": prev, "files": files,
             "line": continues + ": would copy "
                     + (", ".join(files) if files else "its restart files")}]


def takes_sentence(items: List[dict]) -> str:
    """:func:`at_launch`'s items as one sentence -- the one item's line, or
    for several upstreams *at launch: takes <files> from <stage>; ... --
    each from its newest run, which must have finished*."""
    if len(items) == 1:
        return items[0]["line"]
    return ("at launch: takes "
            + "; ".join(f"{', '.join(t['files'])} from `{t['from']}`"
                        for t in items)
            + " -- each from its newest run, which must have finished")


def readiness(calc, stage: str) -> Readiness:
    """``stage``'s answer (`job-system.md`, *The task*), each run taken by
    default: for a stage prepared, what its first launch would take.
    ``calc`` is the calculation as the verb
    opened it (`calculation.open`, A16): its description, template and
    plan, read once."""
    from .group import members_of
    from .materialize import ever_launched
    from ..runrecord import LaunchRecordError
    jobset = calc.jobset
    job = calc.job(stage)
    group = calc.group_of(stage)
    members, launched = None, False
    if job is not None:
        members = members_of(job)
        try:
            launched = ever_launched(calc, job)
        except LaunchRecordError as exc:
            # A RECORD THAT DOES NOT READ is this stage's answer, in its
            # reader's words, which name the way out -- the ladder's other
            # rows stand.
            return Readiness(stage, group, prepared=True, why=str(exc),
                             blocked="unreadable", job_members=members)
    if not calc.task.holds(stage):
        # A STAGE THE DESCRIPTION NO LONGER HOLDS -- removed (`job-system.md`,
        # *The states*), its row kept, or dropped by a later prep: compared
        # with nothing, and launched by nothing (`left_the_description`).
        return Readiness(stage, group, prepared=job is not None,
                         launched=launched,
                         why="the description no longer holds it",
                         job_members=members)
    if job is not None:
        # CHANGED SINCE PREPARED -- its records now against what its prep
        # recorded, a read (`prepared_with.changes`; `job-system.md`, *The
        # task*): said, never a refusal, nor a wait -- what cannot be
        # compared now is said as such.
        from .prepared_with import changes
        compared = changes(calc, stage)
        since = dict(changed=compared.differences,
                     uncompared=compared.uncompared,
                     # AND THE JOB REQUEST'S OTHER GROUPING, a note: it
                     # launches in the job prep formed.
                     regrouped=regrouped(calc, stage))
        if launched:
            # LAUNCHED, an older molbuilder's prep among them: its runs are
            # what they are -- running, finished -- and where its group's
            # next step is a launch, status gives its prep there instead
            # (`runstatus._steps`).
            return Readiness(stage, group, prepared=True, launched=True,
                             job_members=members, **since)
        older = calc.older_prep(stage)
        if older is not None:
            # PREPARED BY AN OLDER MOLBUILDER (`Calculation.older_prep`):
            # launch refuses what that prep wrote (`submit`), so the stage
            # waits for its own prep, said with its line (`job-contracts.md`
            # § 6.1b, *Refused at acting*).
            from .commands import block, prep_of
            return Readiness(
                stage, group, prepared=True, blocked=PREPARED_BEFORE,
                why=(f"{older} --\n"
                     + block(prep_of([stage], calc=calc))),
                job_members=members, **since)
        cont, gather, why = first_launch_takes(calc, stage)
        if why:
            # A REFUSAL WAITS for a run the stage builds on -- or, the stage
            # it was prepared to continue from since removed, for its own
            # prep (`continuation`).
            from .continuation import source_stage
            prev = source_stage(calc, stage)
            gone = prev is not None and not calc.task.holds(prev)
            return Readiness(stage, group, prepared=True, why=why,
                             blocked=SOURCE_REMOVED if gone else "waits",
                             job_members=members, **since)
        return Readiness(stage, group, prepared=True, ready=True,
                         takes=_takes_lines(cont, gather),
                         job_members=members,
                         prepared_by=_prepared_by_another(calc, job),
                         **since)
    if calc.unread:
        # A DESCRIPTION THAT DOES NOT READ, in a calculation opened as
        # prepared (`calculation.open`): a stage not prepared waits for it,
        # in its reader's words.
        return Readiness(stage, group, why="; ".join(calc.unread))
    if group is not None and jobset is not None:
        # PUT INTO A LAUNCHED GROUP it was not launched with: its prep, and
        # its group's launch, are refused -- said here, with the way on.
        from ..runrecord import LaunchRecordError
        try:
            hit = launched_without(calc, group)
        except LaunchRecordError as exc:
            return Readiness(stage, group, why=str(exc))
        if hit and stage in hit[1]:
            return Readiness(stage, group, why=joined_launched(
                calc, group, *hit))
    from .continuation import unreadable
    try:
        items = at_launch(calc, stage)
    except unreadable() as exc:
        # A TEMPLATE PREP WOULD REFUSE is said, never raised: it waits for
        # the fix before it can be prepared.
        return Readiness(stage, group,
                         why=f"what `{stage}` continues from cannot be read: "
                             f"{exc}")
    return Readiness(stage, group, ready=True, takes=[takes_sentence(items)])


def _prepared_by_another(calc, job) -> Optional[str]:
    """The molbuilder that prepared ``job``'s files, in words, when it is
    not this one -- read off its deck's own record (`deck_record.written_by`)
    where prep wrote it: the stage's folder, or a run of points' first
    point (`transport.stages.point_folders`) -- else ``None``: this one wrote
    it, or the deck is not there to say."""
    from .. import __version__
    from ..calcdirs import prepared_folder
    from ..deck_record import molbuilder_words, written_by
    from .materialize import job_folder
    from .points import rung_points_of
    try:
        folder = job_folder(calc, job)
        points = rung_points_of(calc, job.name)
        text = ((prepared_folder(folder, points[0].prepared) if points
                 else folder) / job.script).read_text(errors="replace")
    except (OSError, ValueError, KeyError):
        return None
    by = written_by(text)
    return None if by == __version__ else molbuilder_words(by)


def _takes_lines(cont, gather) -> List[str]:
    """What a first launch would take now, one line each: the run it
    continues from, with the files it would copy; or, for a transport rung,
    one line per file (a file every point takes from one run said once; a
    file each point takes from its own point of one run, that run and the
    count); or, taking nothing, *continues from no run -- the calculation's
    structure* (`runrecord.no_run_said`)."""
    from ..runrecord import CONTINUES_FROM, gathered_said, no_run_said
    if cont is not None:
        return [cont.line(cont.carries or (), would=True)]
    srcs: Dict[str, list] = {}
    for _point, inputs in (gather or ()):
        for src, fn in inputs:
            if src not in srcs.setdefault(fn, []):
                srcs[fn].append(src)
    out = []
    for fn, where in srcs.items():
        if len(where) == 1:
            out.append(gathered_said(fn, where[0]))
            continue
        # THE RUN a point lies in (`RunRef.run_folder`), the folders below
        # it its point's levels (a frame, a voltage).
        runs = {str(w.run_folder()) for w in where}
        out.append(gathered_said(fn, f"{runs.pop()} ({len(where)} points)")
                   if len(runs) == 1
                   else gathered_said(fn, ", ".join(str(w) for w in where)))
    return out or [f"{CONTINUES_FROM} {no_run_said(False)}"]


def ladder(calc) -> List[Readiness]:
    """Every stage of the description, in ladder order, with its answer --
    ``calc`` the calculation as the verb opened it (A16)."""
    return [readiness(calc, st.name) for st in calc.task.stages]


@dataclass
class TaskState:
    """THE TASK AS THE READY DOOR READS IT, ONCE (`job-system.md`, *The
    task*): every stage's answer in ladder order and every group's -- what `prep task` shows
    before it asks, what `launch task` sends with nothing named, what
    `status` lists and what Task setup's folder answer carries."""
    stages: List[Readiness]
    #: The job request's groups (:func:`groups`) -- what `prep task` and
    #: Task setup form and offer.
    groups: List[GroupAnswer]
    #: WHAT LAUNCH SENDS AND `status` SHOWS (:func:`listed_groups`): the
    #: jobs prep formed, as the plan records them, then the job request's
    #: groups of the stages not prepared.
    listed: List[GroupAnswer] = field(default_factory=list)

    @property
    def prep_offer(self) -> List[int]:
        """The groups `prep task` offers (:func:`prep_offer`)."""
        return prep_offer(self.groups)

    @property
    def launch_offer(self) -> List[int]:
        """The groups `launch task` sends with nothing named
        (:func:`launch_offer`) -- jobs prep formed."""
        return launch_offer(self.listed)

    def text(self) -> str:
        """The groups as `prep task` shows them (:func:`groups_text`)."""
        return groups_text(self.groups)

    def listed_text(self) -> str:
        """The groups as `launch task` shows them: the jobs prep formed,
        then the stages not prepared (:func:`groups_text`)."""
        return groups_text(self.listed)


def task_state(calc) -> TaskState:
    """The calculation's :class:`TaskState` -- ``calc`` as the verb opened
    it (`calculation.open`, A16), every file read once there."""
    answers = ladder(calc)
    # THE JOB REQUEST'S GROUPS -- none where it does not read, in a
    # calculation opened as prepared: what prep formed is listed alone.
    gs = groups(calc.request, answers) if calc.request is not None else []
    from ..joblist import Asked
    from .group import formed_again
    jobs = calc.jobset.jobs if calc.jobset is not None else []
    asked = Asked()
    for g in gs:
        g.prep_with = formed_again(calc.request, jobs, [g.number])
        if all(a.prepared for a in g.answers):
            g.held = held_by_sequence(calc, g.number, asked=asked)
    # A LAUNCHED GROUP'S MEMBERS ARE FIXED: one whose members changed says
    # so -- the rule asked once here for every reader (`job-system.md`,
    # *The task*).
    from ..runrecord import LaunchRecordError
    for g in gs:
        if not g.launched:
            continue
        try:
            hit = launched_without(calc, g.number)
        except LaunchRecordError:
            # A RECORD THAT DOES NOT READ is its member's own row,
            # *unreadable*, in its reader's words -- never a change of
            # members.
            continue
        if hit:
            g.members_changed = joined_launched(calc, g.number, *hit)
    return TaskState(answers, gs, listed_groups(calc, answers, gs,
                                                asked=asked))


def formed_groups(calc, answers: List[Readiness], *, asked=None
                  ) -> List[GroupAnswer]:
    """THE JOBS PREP FORMED, in the plan's order (`model.JobSet.groups`):
    each its number and members as the plan records them, each member's
    answer -- ``answers``' where the description holds it, else read here,
    a prepared stage the description no longer holds among them -- and the
    sequence still going that holds it, asked of those members.  A job
    holding no stage the description holds is not listed: its stages are
    removed, and nothing launches them (`job-system.md`, *The states*).
    ``[]`` with no plan, and for a benchmark's."""
    from ..identity import stage_key
    from .model import KIND_LADDER
    js = calc.jobset
    if js is None or js.kind != KIND_LADDER:
        return []
    by = {stage_key(a.stage): a for a in answers}
    out: List[GroupAnswer] = []
    for number, members in js.groups():
        if not any(calc.task.holds(m) for m in members):
            continue
        g = GroupAnswer(number, list(members),
                        [by.get(stage_key(m)) or readiness(calc, m)
                         for m in members], formed=True)
        g.held = held_by_sequence(calc, number, members=members, asked=asked)
        g.members_changed = left_the_description(calc, number, members)
        out.append(g)
    return out


def left_the_description(calc, number: int,
                         members: List[str]) -> Optional[str]:
    """A JOB PREP FORMED HOLDING A STAGE THE DESCRIPTION NO LONGER HOLDS --
    ``members``, group ``number``'s as the plan records them: launched whole
    it would run a stage removed (`job-system.md`, *The states*: removed,
    nothing launches it), so it is offered by no verb and its launch whole
    is refused (R-L7) -- the stage named, and the way on: never launched,
    its prep, which forms the job without it (`commands.prep_of`);
    launched, each other member launched again alone; a job of removed
    stages alone, none: described again, it is what its files say.
    ``None`` when the description holds every member."""
    from .commands import block, command, launch_lines, prep_of
    from .materialize import ever_launched
    gone = [m for m in members if not calc.task.holds(m)]
    if not gone:
        return None
    kept = [m for m in members if calc.task.holds(m)]
    named = ', '.join(f'`{m}`' for m in gone)
    if not kept:
        return (f"group {number}'s job holds {named} alone, which the "
                f"description no longer holds -- nothing launches a stage "
                f"removed; described again, it is what its files say.")
    said = (f"group {number}'s job holds {named}, which the description no "
            f"longer holds -- launched whole it would run it")
    if any(j is not None and ever_launched(calc, j)
           for j in (calc.job(m) for m in members)):
        return (said + "; launch each other member again alone --\n"
                + block([ln for m in kept
                         for ln in launch_lines(TASK, m, base=calc.base)]))
    return (said + "; its prep forms the job without it --\n"
            + block(prep_of(kept, calc=calc)
                    or [command("prep", TASK, base=calc.base)]))


def listed_groups(calc, answers: List[Readiness],
                  gs: List[GroupAnswer], *, asked=None) -> List[GroupAnswer]:
    """WHAT LAUNCH SENDS AND `status` SHOWS, by number (`job-system.md`,
    *The task*): the jobs prep formed (:func:`formed_groups`), then, for
    the stages no prep has formed a job of, the job request's group they
    are in (``gs``, :func:`groups`) -- its members not prepared alone."""
    from ..identity import stage_key
    formed = formed_groups(calc, answers, asked=asked)
    taken = {stage_key(m) for g in formed for m in g.members}
    rest: List[GroupAnswer] = []
    for g in gs:
        pairs = [(m, a) for m, a in zip(g.members, g.answers)
                 if stage_key(m) not in taken]
        if not pairs:
            continue
        r = GroupAnswer(g.number, [m for m, _a in pairs],
                        [a for _m, a in pairs])
        r.prep_with, r.held = g.prep_with, g.held
        rest.append(r)
    return sorted(formed + rest, key=lambda g: (g.number, not g.formed))


def groups(request, answers: List[Readiness]) -> List[GroupAnswer]:
    """The job request's groups, in order, each with its members' answers
    (``answers``, :func:`ladder`'s)."""
    by = {a.stage: a for a in answers}
    out: List[GroupAnswer] = []
    for name, entry in request.stages.items():
        if not out or out[-1].number != entry.group:
            out.append(GroupAnswer(entry.group, [], []))
        out[-1].members.append(name)
        out[-1].answers.append(by[name])
    return out


def prep_offer(gs: List[GroupAnswer]) -> List[int]:
    """The groups `prep task` offers pre-selected (`job-system.md`, *The
    task*): every one that needs a prep (:attr:`GroupAnswer.needs_prep`),
    and preparable."""
    return [g.number for g in gs if g.needs_prep and g.preparable]


def launch_offer(gs: List[GroupAnswer]) -> List[int]:
    """The groups `launch task` sends with nothing named (`job-system.md`,
    *The task*): prepared as described, never launched, and what each
    member takes is there (:attr:`GroupAnswer.launchable`)."""
    return [g.number for g in gs if g.launchable]


def groups_text(gs: List[GroupAnswer]) -> str:
    """The groups as `prep task` and `launch task` show them: each group's
    number, then each member, where it stands, and what it takes or waits
    for."""
    from ..identity import jobs_as_typed
    from .commands import block
    width = max([len(a.stage) for g in gs for a in g.answers] + [5])
    out = []
    for g in gs:
        out.append(f"  group {g.number}  ({g.said})")
        for a in g.answers:
            out.append(f"    {a.stage:<{width}}  {a.state:<9}  {a.detail}")
    # A GROUP A SEQUENCE HOLDS names where to follow it, as `status`'s step
    # does (`job-system.md`, *The next step*) -- its command a line of its
    # own (§ 5.3).
    held = [g for g in gs if g.held]
    if held:
        one = len({g.held[0].id for g in held}) == 1
        named = ("group " if len(held) == 1 else "groups ") + ", ".join(
            str(g.number) for g in held)
        out.append(("  a sequence still going holds " if one else
                    "  sequences still going hold ") + named
                   + (" -- follow it:\n" if one else " -- follow them:\n")
                   + block([jobs_as_typed("status")]))
    return "\n".join(out)


def way_back(stage: str, *, calc, launched: bool) -> str:
    """How a prepared stage is made as its records give it now
    (`job-system.md`, *The task*) -- the one composer of a stage's way back:
    never launched, its group prepared again; launched, its group prepared
    again as long as what it computes is unchanged, else
    `commands.redo_launched` (`execution/job-request.md` § 5) -- and a
    launched group whose members changed, which prep does not prepare
    again (R-P5), the group rule's way on (:func:`joined_launched`).
    ``launched`` is the caller's answer from the one rule
    (`materialize.ever_launched`)."""
    request = calc.request
    g = request.group_of(stage) if request is not None else None
    from .commands import block, prep_of, redo_launched
    if g is not None and not launched:
        return ("prepare its group again -- it was never launched:\n"
                + block(prep_of([stage], calc=calc)))
    if g is not None:
        hit = launched_without(calc, g)
        if hit:
            return joined_launched(calc, g, *hit)
        return ("prepare its group again -- a launched stage is prepared "
                "again for its job request, each deck the same calculation "
                "as its runs ran:\n" + block(prep_of([stage], calc=calc))
                + "\n  For a change of what it computes, "
                + redo_launched(stage, calc=calc))
    return redo_launched(stage, calc=calc)


__all__ = ["way_back", "SOURCE_REMOVED", "PREPARED_BEFORE", "ITS_PREP_CLEARS", "Readiness", "GroupAnswer", "TaskState", "task_state",
           "readiness", "launched_without", "held_by_sequence", "held_why",
           "sequence_sent",
           "joined_launched", "changed_after_run", "ran_in_group",
           "joins_ran_group", "regrouped",
           "launched_stage",
           "first_launch_takes",
           "at_launch", "takes_sentence", "ladder", "groups", "formed_groups",
           "left_the_description", "listed_groups", "prep_offer",
           "launch_offer", "groups_text"]
