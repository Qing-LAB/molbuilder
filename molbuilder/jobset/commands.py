"""What molbuilder prints for a person to type -- every `molbuilder jobset`
line a verb, a refusal, a next step or a status names, composed here once
(`execution/job-system.md` § 5.3: *what molbuilder prints, you can type*).

**Module:** L2 (jobset).  A line composed here is ONE command:

* the calculation named by its address from the projects root, every time
  (:func:`bundle_flag`);
* a launch's mode stated where this calculation's config sets none -- one
  line per mode its machine takes, each typeable (:func:`launch_lines`);
* any prose after ``#``.

What a text read LATER says about a launch -- a deck's header, a result's
remedy -- is `identity.launch_as_typed`: it is read wherever it was copied, so
it names no folder.  A layer below this one (a machine record's refusal, a
wrapper's banner) cannot import it and prints plain text by the same rules.
"""
from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

#: The program as a person types it, the kinds and the grammar every line
#: takes -- the naming module's (`identity`), which a text read later says
#: too.
from ..identity import BENCH, JOBSET_PROG, TASK, as_typed, words_for


def prep_group_lines(numbers, *, base) -> List[str]:
    """The prep of the groups ``numbers`` -- one command."""
    return [command("prep", *words_for(TASK, groups=list(numbers)),
                    base=base)]


def prep_sequence_lines(numbers, *, base) -> List[str]:
    """The prep of the groups ``numbers`` as ONE job launching each in turn,
    its header written too (`job-system.md` § 6.0, *A sequence of
    groups*) -- one command."""
    return [command("prep", *words_for(TASK, groups=sorted(numbers)),
                    base=base, flags=("--one-job",))]


def bundle_flag(base) -> str:
    """`` --bundle <address from the projects root>`` -- every time.  A line
    is pasted where its reader is, and the reader moves: an omitted
    ``--bundle`` means the working folder (`job-contracts.md` § 2.5b), so a
    line that left it out because it was printed inside the calculation
    acted on whatever calculation the next shell stood in.  A folder outside the projects tree is
    named by its full path, which `--bundle` refuses by name -- never a line
    with no calculation in it.  The address is quoted as the shell needs
    it: a folder name may hold a space."""
    from ..projects import address
    return f" --bundle {shlex.quote(address(base))}"


def option_flag(name: str) -> str:
    """AN OPTION AS IT IS TYPED -- its name with dashes (``laser_nm`` ->
    ``--laser-nm``): the one spelling of a declared option, an export's ask
    (`model/datafiles.md` § 5a) and a summary's option (`summarize.SumOption`)
    alike -- the option a command offers, and how every refusal, note and
    next step names it."""
    return "--" + name.replace("_", "-")


def command(verb: str, *words, base, flags=()) -> str:
    """``molbuilder jobset <verb> <words> <flags>`` and the calculation's
    ``--bundle``: one command.  ``base`` is required -- the calculation a
    line acts on is never left to where it happens to be pasted (D1); pass
    ``None`` for a line that names none (`molbuilder describe`, `probe`).  A word that is
    ``None`` is left out -- the verb's form without it -- never printed as
    ``None``."""
    parts = [JOBSET_PROG, verb, *(str(w) for w in words if w is not None),
             *(str(f) for f in flags)]
    return " ".join(parts) + (bundle_flag(base) if base is not None else "")


def summarize_line(base, asked=(), typed=()) -> str:
    """``summarize task`` on the calculation, as a line that runs as printed,
    each value only the person knows asked for in words after its ``#``
    (`job-system.md` § 5.3) -- ``asked``, the summary's options that ask
    (`summarize.asked_of`: each its ``name`` and the words it ``asks`` in);
    ``typed``, the options the person typed, ``(name, value)`` each, kept
    on the line as a line offered again keeps its flags (:func:`_typed_words`).
    The next step's line and a summary's own asking line alike."""
    flags = _typed_words([(option_flag(name), value)
                          for name, value in typed])
    asks = "; ".join(f"then the same with {option_flag(o.name)} and "
                     f"{o.asks}" for o in asked)
    return (command("summarize", TASK, base=base, flags=flags)
            + (f"   # {asks}" if asks else ""))


def configured_mode() -> Optional[str]:
    """The launch mode this machine's config states, or ``None`` --
    `runtime_config.get_launch_mode`, the reader `launch` falls back on."""
    from ..runtime_config import RuntimeConfigError, get_launch_mode
    try:
        return get_launch_mode() or None
    except RuntimeConfigError:
        return None          # a malformed config is `launch`'s to refuse


def takes_a_queue(base, target: Optional[str] = None) -> bool:
    """Whether a launch of this calculation can go to a queue: the machine
    it launches on names one -- its record's scheduler kind has a queue, the
    test a header is written on (`runwrap._render_sbatch_for`) -- so a launch
    to it can be sent.  The calculation's own copy of its machine's record answers
    once it is set to one; before that, the record of the machine named for
    its first prep (``target``).  A machine that cannot be told -- no record
    yet, or several on file and none named -- is taken to have one: the prep
    that sets it answers first.  The calculation's own copy that does not
    read, or names no machine, is refused in its words
    (`scheduler.record.MachineRecordUnreadable`, a file refused at the
    edge, `job-contracts.md` § 6.1) -- never a launch offered either way;
    a door that answers more gently by design catches the mark
    (`runstatus.views_of`)."""
    from ..scheduler import AmbiguousTarget, UnknownTarget, machine_for
    try:
        rec = machine_for(base, target=target)
    except AmbiguousTarget:
        return True                     # the prep that sets it asks first
    except UnknownTarget as exc:
        if exc.name is None:
            # THE CALCULATION'S OWN COPY of its machine's record, there and
            # unusable: its words, never *ready* with both lines offered.
            raise
        return True                     # the prep that sets it refuses first
    return rec is None or rec.kind.queue


def modes_taken(base, target: Optional[str] = None) -> Tuple[str, ...]:
    """THE MODES THE CALCULATION'S MACHINE TAKES, one answer
    (`job-system.md` § 5.3): ``direct``, and ``submit`` where its record's
    kind has a queue (:func:`takes_a_queue`) -- asked by every launch line
    (:func:`launch_lines`), by the refusal for want of a mode
    (`_cli.each_mode`, R-L4) and by the next step's ``modes``
    (`runstatus.GroupStep`)."""
    return (("direct", "submit") if takes_a_queue(base, target)
            else ("direct",))


def launches_here(base, target: Optional[str] = None) -> bool:
    """Whether the calculation is launched on THIS machine -- the machine
    it is set to (`scheduler.record.calculation_machine`, M-3), or before
    its first prep the one named for it (``target``), is this one."""
    from ..scheduler.record import LOCAL_TARGET, calculation_machine
    return (calculation_machine(base) or target
            or LOCAL_TARGET) == LOCAL_TARGET


@dataclass(frozen=True)
class LaunchFlag:
    """One flag a launch reads -- a fact of how the launch SENDS what prep
    wrote, never a value of the job: every value is prep's, and the one a
    launch may restate is a submitted job's wall (`job-system.md` § 6.0;
    the user, 2026-10-17)."""
    #: As typed.
    flag: str
    #: The modes that read it.
    modes: Tuple[str, ...]
    #: The launches that read it: a task's, a benchmark's (a grouped one,
    #: when ``grouped``).
    kinds: Tuple[str, ...]
    #: What it is, in the words a refusal says it in.
    what: str
    #: A benchmark's grouped walk only -- a named trial is sent alone.
    grouped: bool = False
    #: The value of the scheduler's line it restates -- the kind's words
    #: for it (`scheduler/kinds.toml`, `restate`).
    says: Optional[str] = None


#: EVERY FLAG A LAUNCH READS beside the work it names and how it asks
#: (`--mode`, `--yes`, `--dry-run`): what the verb records as typed and
#: refuses where it would not be read (`_cli._refuse_flags_without_effect`),
#: what a line offering the launch in another mode keeps
#: (:func:`launch_with`), and what the line a launch sends restates
#: (`submit._sbatch_request`).
LAUNCH_FLAGS: Tuple[LaunchFlag, ...] = (
    LaunchFlag("--time", modes=("submit", "ask"), kinds=(TASK, BENCH),
               what="a submitted job's time limit, restated on the line that "
                    "sends it",
               says="wall"),
    LaunchFlag("--only", modes=("submit", "ask"), kinds=(BENCH,),
               what="one side of a benchmark, sent to its queue",
               grouped=True),
    LaunchFlag("--trial-timeout", modes=("submit", "direct"),
               kinds=(BENCH,), what="a benchmark's per-trial bound",
               grouped=True),
    LaunchFlag("--foreground", modes=("direct",), kinds=(TASK, BENCH),
               what="waits for a run here"),
    # WHAT A STAGE'S RUN TAKES (`job-system.md` § 5.4) -- a benchmark's
    # trial starts cold always, from its deck (§ 7).
    LaunchFlag("--cold", modes=("submit", "ask", "direct"), kinds=(TASK,),
               what="a stage's run taking nothing from a run before"),
    LaunchFlag("--from", modes=("submit", "ask", "direct"), kinds=(TASK,),
               what="the run a stage's run continues from"),
    LaunchFlag("--gather", modes=("submit", "ask", "direct"), kinds=(TASK,),
               what="a transport stage's inputs, taken anew"),
)


# WHAT A LAUNCH RESTATES IS A VALUE EVERY KIND WITH A QUEUE STATES THE WORDS
# OF (`scheduler.kinds.RESTATES`, checked on every kind as it is read), or
# nothing here imports.
from ..scheduler.kinds import RESTATES as _RESTATES  # noqa: E402
if not {f.says for f in LAUNCH_FLAGS if f.says} <= set(_RESTATES):
    raise ImportError("a launch flag restates a value no scheduler kind is "
                      f"asked to state ({', '.join(_RESTATES)})")


def launch_flag(flag: str) -> LaunchFlag:
    """The row of :data:`LAUNCH_FLAGS` for ``flag``."""
    return next(f for f in LAUNCH_FLAGS if f.flag == flag)


def _typed_words(typed, mode: Optional[str] = None) -> List[str]:
    """``typed`` -- ``(flag, value)`` pairs as the verb records them, a
    switch's value ``True`` -- as the words of a line, each value quoted;
    with ``mode``, only the flags that mode reads (:data:`LAUNCH_FLAGS`; a
    flag no row names -- `--yes` -- is every mode's).  The one shape typed
    flags travel in, to every line offered again -- a launch line, a
    summary's asking line (:func:`summarize_line`)."""
    read = {f.flag: f.modes for f in LAUNCH_FLAGS}
    return [x for flag, value in typed
            if mode is None or mode in read.get(flag, (mode,))
            for x in ((flag,) if value is True
                      else (flag, shlex.quote(str(value))))]


def launch_with(kind: str, *words, base, mode: str, typed=(),
                groups=()) -> str:
    """The launch of ``words`` with ``mode`` stated, and the flags it was
    typed with (``typed``, ``(flag, value)`` pairs as the verb records them,
    a switch's value ``True``)
    that ``mode`` reads (:data:`LAUNCH_FLAGS`; a flag no row names --
    `--yes` -- is every mode's).  What a
    line says when it offers a launch again in another mode: the whole
    command, never *"the same command with --mode X"*, an edit to a line the
    person may never have typed -- a bare launch takes its mode from config
    (`job-system.md` § 5.3)."""
    return command("launch", *words_for(kind, *words, groups=groups),
                   base=base, flags=(*_typed_words(typed, mode), "--mode",
                                     mode))


def launch_lines(kind: str, *words, base,
                 target: Optional[str] = None, typed=(),
                 groups=()) -> List[str]:
    """The launch of ``words`` as a person types it: the bare line where the
    calculation is launched on this machine and this machine's config names
    a mode -- `launch` takes it -- else one line per mode the calculation's
    machine takes (:func:`modes_taken`), each a command (never
    ``--mode submit|direct``, which bash reads as a pipe).  A calculation
    set to another machine is launched there, whose config this one does
    not read: its lines state their mode.  ``typed`` are the flags every
    line carries, ``(flag, value)`` pairs as :func:`launch_with` takes them
    (``("--cold", True)``, ``("--from", run)``); ``groups`` the groups it
    names."""
    if configured_mode() and launches_here(base, target):
        return [command("launch", *words_for(kind, *words, groups=groups),
                        base=base, flags=_typed_words(typed))]
    # EACH LINE SAYS WHAT IT DOES, the machine named as its record names it
    # (`job-system.md` § 5.3, *What molbuilder prints, you can type*; the
    # user, 2026-10-25: "just claim what it is doing: submitting to execute
    # on sol").
    from ..scheduler.record import LOCAL_TARGET, calculation_machine
    machine = calculation_machine(base) or target or LOCAL_TARGET
    on = "this machine" if machine == LOCAL_TARGET else machine
    said = {"direct": f"   # runs directly on {on}",
            "submit": f"   # submits to {on}'s queue"}
    return [launch_with(kind, *words, base=base, mode=mode, typed=typed,
                        groups=groups) + said[mode]
            for mode in modes_taken(base, target)]


def lines(verb: str, kind: str, *words, base) -> List[str]:
    """The command lines for ``verb`` -- a launch's from
    :func:`launch_lines`, any other verb's one :func:`command` -- so a caller
    that names a verb it was handed cannot print a launch with no mode."""
    if verb == "launch":
        return launch_lines(kind, *words, base=base)
    return [command(verb, *words_for(kind, *words), base=base)]


def prep_of(stages, *, calc) -> List[str]:
    """THE PREP THAT PREPARES ``stages`` AGAIN, one command: the job
    request's groups that hold them now, and every group the members of
    their prepared jobs are in now (`group.formed_again`, R-P6) -- by the
    job request's numbers, which `prep task --group N` reads, never the
    numbers prep gave its jobs, which `launch task --group N` reads
    (`job-system.md` § 3).  ``[]`` where the job request holds none of them,
    or does not read.  ``calc`` the calculation as the verb read it
    (A16)."""
    from .group import formed_again
    request = calc.request
    if request is None:
        return []
    numbers = sorted({request.group_of(s) for s in stages} - {None})
    if not numbers:
        return []
    jobs = calc.jobset.jobs if calc.jobset is not None else []
    return prep_group_lines(formed_again(request, jobs, numbers),
                            base=calc.base)


def run_first(stage: str, *, calc) -> List[str]:
    """Run ``stage`` first -- its group's prep, then its group's launch: the
    remedy every refusal that waits on a stage not prepared gives; ``calc``
    the calculation as the verb read it (A16)."""
    base, request = calc.base, calc.request
    g = request.group_of(stage) if request is not None else None
    if g is None:
        return launch_lines(TASK, stage, base=base)
    return prep_of([stage], calc=calc) + launch_lines(
        TASK, base=base, groups=[g])


def name_a_stage(verb: str, kind: str, refs, *, base) -> str:
    """``name one -- coarse ('#1'), medium ('#2'):`` and the command for the
    first -- what every verb that acts on ONE stage says when none was named.
    ``refs`` are the stages the verb takes, first the one to offer."""
    from ..identity import render_stage_choices
    refs = list(refs)
    if not refs:
        return "name a stage."
    return (f"name one -- {render_stage_choices(refs)}:\n"
            + block(lines(verb, kind, refs[0].name, base=base)))


def block(text_lines, pad: str = "    ") -> str:
    """Lines indented as a command block under a sentence -- a sentence
    ending ``--`` that introduces them (``Launch it --``)."""
    return "\n".join(pad + ln for ln in text_lines)


def said_lines(text: str) -> List[str]:
    """A composed way on, as a step's lines: each of its lines, the
    commands among them, in order."""
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def reason_of(refusal: str) -> str:
    """A refusal's reason in one line, for a row beside others: its first
    line, less the sentence that ends ``--`` introducing the commands of
    its :func:`block` below -- the commands are the next step's to print
    (`runstatus.render_steps`)."""
    first = refusal.splitlines()[0] if refusal else ""
    if not first.rstrip().endswith("--"):
        return first
    reason, sep, _intro = first.rpartition(".  ")
    return reason + "." if sep else first.rstrip(" -")


def with_notes(words: str, notes) -> str:
    """``words`` with each of ``notes`` after it, ``; `` between -- one
    sentence, so the full stop ``words`` ends on goes: a stage's row
    (`ready.Readiness.detail`) and a group's step (`runstatus`)."""
    notes = [n for n in notes if n]
    if not notes:
        return words
    return words.rstrip(".") + "".join(f"; {n}" for n in notes)


def launch_save_note(group: str, inside=None) -> str:
    """WHAT A GROUP'S FIRST LAUNCH SAVES THE FOLDER BEFORE, as its note says
    it (`checkpointing.md` § 9, *The note an act writes*): ``launch task``
    and the group, named by its number and members (`group.named`) --
    and, for a launch inside a sequence's job (``inside``, `submit.Inside`),
    the job and the sequence, so a state the job took is told from one the
    person's own launch took (the user, 2026-11-01).  Composed here and read
    back here (:func:`names_launch_of`)."""
    what = f"{LAUNCH_NOTE}{group}"
    if inside is not None:
        what += f", in job {inside.job} (sequence {inside.name})"
    return what


#: THE WORDS A TASK'S PREP'S AND LAUNCH'S SAVED STATE OPENS WITH -- composed here
#: and read back here, so a state is told by its own words and never by
#: the checkpoint's note around them.
PREP_NOTE, LAUNCH_NOTE = f"prep {TASK} ", f"launch {TASK} "


def prep_save_note(members) -> str:
    """How a prep's saved state names what it prepares (`checkpointing.md`
    § 9, *The note an act writes*): ``prep task`` and each group in its
    words (``members``, each `group.named`'s, or :func:`copied_in_note`'s
    for a member copied in) -- read back by :func:`names_copy_of`."""
    return PREP_NOTE + ", ".join(members)


def copied_in_note(who: str, source: str) -> str:
    """How a prep's saved state names a member it copied in from ``source``,
    in the one composer's words (`runrecord.copied_in_said`), read back by
    :func:`names_copy_of`."""
    from ..runrecord import copied_in_said
    return f"{who}, {copied_in_said(source)}"


def names_copy_of(note: str, who: str) -> bool:
    """Whether a saved state's ``note`` is a prep's that copied ``who`` in."""
    return PREP_NOTE in note and copied_in_note(who, "") in note


def names_launch_of(note: str, who: str) -> bool:
    """Whether a saved state's ``note`` is one :func:`launch_save_note`
    wrote for the group whose members are ``who`` (``(a, b)``) -- typed, or
    inside a sequence's job.  A stage name holds no comma, so the job's
    words never read as a member."""
    if f"{LAUNCH_NOTE}group" not in note:
        return False
    group, _sep, _job = note.rstrip().partition(", in job ")
    return group.endswith(who)


def rollback(what: str, *, base, prep_anew: bool = True) -> str:
    """How ``what`` is redone: the state saved before it, restored, and a
    prep anew (user, 2026-10-02: *"refuse it, redo via rollback"*;
    `job-system.md` § 5.0) -- the way back from what is not done again in
    place: a prepared benchmark, a prep made for another machine, groups
    launched; ``prep_anew`` ``False`` where the restore alone is the way
    back -- a stage removed, back as it was (R-L5).  A launched stage's own
    way back, the three lines, is :func:`redo_launched`.

    WHICH STATE is the person's to pick, so it is asked for in words, never
    a ``<state>``; the list that shows them is a command, and both verbs
    name the folder -- by its path, `checkpoint`'s ``-p`` -- every time,
    as every printed line names its calculation (:func:`bundle_flag`)."""
    return (f"go back to the state saved before {what}"
            + (", and prep anew" if prep_anew else "") + " -- "
            + _saved_states(base))


def _saved_states(base) -> str:
    """The folder's saved states, and how one is restored -- the command
    that lists them and the one that restores the one picked, each naming
    the folder."""
    from ..identity import checkpoint_as_typed
    shown, restore = checkpoint_as_typed(Path(base).resolve())
    return ("the folder's saved states:\n" + block([shown])
            + f"\n  then `{restore}` with the id of the one you pick.")


def ways_to_compute(stage: str, *, calc, points: bool) -> str:
    """THE WAYS TO COMPUTE A STAGE THAT HAS RUN AS DESCRIBED NOW -- prep
    does not prepare it again as another calculation (`job-system.md`,
    *Changed since prepared*, *Changed after it ran*): more voltages
    (``points``, its points changed), an extension of it where the kind
    has one (its ``extension`` part's ``WAY_ON``); another stage with
    these values where the kind's stages are not fixed (`kind_table.pair`);
    or its group started from the beginning (:func:`redo_launched`).  The
    one composer Save's answer and prep's refusals say them in."""
    from ..kind_table import description_part, pair
    task = calc.task
    ways = []
    extension = description_part(str(task.calculation), "extension")
    if points and extension is not None:
        ways.append(extension.WAY_ON)
    kind = pair(str(task.calculation), str(task.engine))
    if kind is None or kind.stages is None:
        ways.append("describe another stage with these values")
    return ("".join(w + "; or " for w in ways)
            + redo_launched(stage, calc=calc))


def redo_launched(stage: Optional[str], *, calc) -> str:
    """How a LAUNCHED stage is changed: its group **started from the
    beginning** (`job-system.md`, *The task*, *Changed since prepared*; the
    user, 2026-10-25) -- the folder saved as it stands, so its runs are kept
    in a saved state; the state saved before its group's first launch
    restored, every run it builds on in it and the group there prepared,
    never launched -- its description and job request as they were then,
    so a change made since is made again there; the group prepared again,
    named by the number prep gave its job, the one the job request saved
    there gives it.  The three lines whole, the
    state named by its id, found in the folder's history by the note its
    launch saved it with (:func:`_state_before`); for a group copied in from
    a finished calculation, the state saved before the prep that copied it
    in.  The group is named by the members it was launched with, as the
    state's note named them (`group.named`, at the launch): the job request
    may hold other members now, and a number shifts when a stage above it is
    removed.  With no such state in the history, the folder's saved states
    are listed to pick it from.  ``calc`` is the calculation as the verb
    read it (A16): its job request and its plan."""
    import shlex
    from ..identity import checkpoint_as_typed
    from ..runrecord import copied_in
    from .group import members_of
    base, request = calc.base, calc.request
    g = (request.group_of(stage)
         if request is not None and stage is not None else None)
    job = calc.job(stage) if stage is not None else None
    ran = members_of(job) if job is not None else (
        request.members(g) if g is not None else [])
    who = f"({', '.join(ran)})"
    # THE JOB AS IT WAS LAUNCHED, by the number prep gave it -- the one its
    # launch's saved state names (`submit`, `group.named` of the plan), and
    # the number the job request restored with it gives the group.
    launched_as = job.group if job is not None else g
    group = (f"group {launched_as} {who}" if launched_as is not None
             else "its group")
    # A GROUP COPIED IN from the finished calculation a transport
    # calculation reuses was launched by no launch of this one: its state is
    # the one saved before the prep that copied it in
    # (`engines/transport-reuse.md`).
    if (stage is not None and g is not None
            and copied_in(calc.home(stage).dir)):
        what = (f"the prep that copied {group} in from "
                f"{Path(calc.task.reuses).name}")
        state = _state_before(base, lambda note: names_copy_of(note, who))
    else:
        what = f"the first launch of {group}"
        state = _state_before(base, lambda note: names_launch_of(note, who))
    # THE DESCRIPTION GOES BACK WITH THE FOLDER (`checkpointing.md`: a
    # restore is whole), so a change made since is made again there; and
    # the prep after it names the group as the job request saved there
    # numbers it -- the number prep gave the job then, never the job
    # request's now, which may number it otherwise (`job-system.md` § 3).
    back = (f"go back to the state saved before {what} -- its description "
            f"and job request go back with it, so a change made since is "
            f"made again there")
    if state is None:
        return (f"start {group} from the beginning: {back}; and prepare it "
                f"again -- " + _saved_states(base))
    folder = shlex.quote(str(Path(base).resolve()))
    _shown, restore = checkpoint_as_typed(Path(base).resolve())
    note = shlex.quote(f"{group} as launched, before going back")
    return (f"start {group} from the beginning -- save the folder as it "
            f"stands, so its runs are kept in a saved state; {back}; "
            f"prepare it again --\n"
            + block([as_typed("checkpoint", "save", "-p", folder, "-m", note),
                     f"{restore} {state}",
                     *(prep_group_lines([launched_as], base=base)
                       if launched_as is not None
                       else [command("prep", TASK, base=base)])]))


def _state_before(base, matches) -> Optional[str]:
    """The id of the state a way back restores -- the newest state, from
    where the folder stands back through the states it came from, whose
    note ``matches`` -- or ``None``: no history, or none there."""
    from ..checkpoint import CheckpointError, Repo
    try:
        repo = Repo(str(base))
        if not repo.initialized:
            return None
        st = repo.standing_at()
        by = {x.id: x for x in repo.states()}
    except (CheckpointError, OSError):
        return None
    while st is not None:
        if matches(st.note):
            return st.short
        st = by.get(st.parent) if st.parent else None
    return None


def every_done_in(unit: str, where: str) -> str:
    """*every call done in <where>* -- what a run of points launched
    again takes over from its own latest run, in its kind's ``unit``
    (`kind_table.run_of_points`): the object of `runrecord.took_over_said`
    wherever it is said -- :func:`relaunch_words`, Task setup's
    (`continuation.Continuation.line`, `continues_said`)."""
    return f"every {unit} done in {where}"


def resumed_from_it(resumes, *, verb: str = "continues") -> str:
    """*the relaxation, not done, continues from it* -- each call of a run
    of points not done in its own latest run that its walk continues from
    the warm files it left there, how far it got after it where its kind
    says (*: 8 of 12 free atoms done, goes on at SIESTA's atom 37 -- …*),
    or its kind's sentence for one that starts over (*the force constants,
    not done, start over -- 01_freq/run-0 finished none of them*) --
    ``resumes`` each ``(its words, where it goes on)``,
    `continuation.resumed_in` -- said after what it takes over:
    :func:`relaunch_words` (*continuing*), Task setup's (*continues*;
    *would continue* before the launch)."""
    return "; ".join(
        at.words if at is not None and at.starts_over
        else f"{words}, not done, {verb} from it"
        + (f": {at.words}" if at is not None else "")
        for words, at in resumes)


def relaunch_words(task, *, points: bool, continues: bool,
                   resumes=(), left_nothing_in: Optional[str] = None) -> str:
    """What a launched stage's next launch takes (`job-system.md` § 5.4), in
    the one sentence prep and `status` say it in, and Task setup's
    *Continues from* where its latest run left nothing
    (`continuation.continues_said`): where its latest run ended
    and left nothing to go on from (``left_nothing_in``, that run's folder,
    `continuation.left_nothing`), that it starts from the beginning, in
    :func:`left_nothing_said`'s words, which launch's own line says too; a
    run of points (``points``) takes over each of its points
    done, in the unit of ``task``'s (`task.Task`) pair (*point*, *call*:
    the kind table's record, `kind_table.run_of_points`), each call not
    done there that its walk continues from the warm files it left
    (``resumes``, `continuation.resumed_in`) said after it
    (:func:`resumed_from_it`); any other stage continues or starts over,
    its job's one fact (`Job.relaunch_continues`).  A call that ran and
    starts over is said after the run's sentence, its kind's reason."""
    from ..kind_table import run_of_points
    from ..runrecord import took_over_said
    over = [(w, at) for w, at in resumes if at is not None and at.starts_over]
    going = [(w, at) for w, at in resumes
             if at is None or not at.starts_over]
    reasons = "".join(f"; {at.words}" for _w, at in over)
    if left_nothing_in:
        return left_nothing_said(left_nothing_in) + reasons
    if points:
        unit = run_of_points(str(task.calculation), str(task.engine)).unit
        said = took_over_said([every_done_in(unit, "its own latest run")])
        also = (f", {resumed_from_it(going, verb='continuing')}"
                if going else "")
        return f"it {said}{also}, or `--cold` runs them all again{reasons}"
    if continues:
        return ("it continues from its own latest run, or `--cold` starts it "
                "over")
    return "it starts over, nothing handed on from a run of its own"


def left_nothing_said(run) -> str:
    """*01_coarse/run-0 left nothing to go on from, so it starts from the
    beginning* -- a launch again that takes nothing from ``run``, its latest
    run (`job-system.md` § 5.4, the one definition): the one sentence
    :func:`relaunch_words` and launch's own line say it in."""
    return f"{run} left nothing to go on from, so it starts from the beginning"


def launch_pending(stage: str, group: Optional[int], attempt,
                   *, base) -> List[str]:
    """The launch that sends ``stage``'s run that is opened and not launched
    -- ``attempt``, its folder: prep's first run goes with its group,
    which goes whole the first time; a run a refused send opened for a stage
    launched before (`paths.opened_by_refused_send`) goes with the
    stage alone, launched again (D4)."""
    from ..paths import opened_by_refused_send
    if group is None or (attempt and opened_by_refused_send(attempt)):
        return launch_lines(TASK, stage, base=base)
    return launch_lines(TASK, base=base, groups=[group])


def target_flags(base, target: Optional[str]) -> tuple:
    """``--target <name>`` where a prep needs one
    (`preparing-for-another-machine.md` § 4): none for a calculation already
    set to its machine -- its copy of the record answers, and the machine
    does not change (`configuration.md` M-3); none for this machine when it
    is the only one on file; the name otherwise."""
    from ..scheduler import choice_required, known_machines
    from ..scheduler.record import LOCAL_TARGET, calculation_machine
    if not target or calculation_machine(base) is not None:
        return ()
    if target == LOCAL_TARGET:
        return (("--target", LOCAL_TARGET)
                if choice_required(known_machines()) else ())
    return ("--target", target)


def stage_lines(kind: str, *, base, groups=(), stages=(),
                from_attempt=None, cold: bool = False,
                target: Optional[str] = None, prepared: bool = False
                ) -> List[str]:
    """What a person types next -- the lines Task setup shows, composed here
    as the terminal composes its own (`task-setup.md` § 11: the page
    composes none).  For a task's ``groups``: their prep -- the machine --
    unless ``prepared``; then, for one group, its launch, with what a group
    of one continues from (``from_attempt``, ``cold``).  For ``stages``
    (one): a benchmark's prep, launch and read; a task's member launched
    again alone, with what it continues from."""
    out: List[str] = []
    if kind == BENCH:
        if not prepared:
            out.append(command("prep", *words_for(kind, *stages), base=base,
                               flags=target_flags(base, target)))
        out += launch_lines(kind, *stages, base=base, target=target)
        out.append(command("summarize", BENCH, *stages, base=base))
        return out
    # WHAT IT CONTINUES FROM, said at its launch.
    launch_flags = ((("--from", from_attempt),) if from_attempt else ()) \
        + ((("--cold", True),) if cold else ())
    if stages:
        return launch_lines(kind, *stages, base=base, target=target,
                            typed=launch_flags)
    if not prepared:
        out.append(command(
            "prep", *words_for(kind, groups=list(groups)), base=base,
            flags=target_flags(base, target)))
    if len(groups) > 1:
        # SEVERAL GROUPS PICKED FOR ONE PREP: each launched as its own job.
        return out
    out += launch_lines(kind, base=base, target=target, groups=list(groups),
                        typed=launch_flags)
    return out


__all__ = ["TASK", "BENCH", "words_for", "bundle_flag", "option_flag",
           "command", "summarize_line",
           "configured_mode", "prep_group_lines",
           "prep_sequence_lines",
           "launch_lines", "lines", "run_first", "name_a_stage",
           "block", "said_lines", "reason_of", "with_notes", "rollback",
           "redo_launched", "ways_to_compute", "prep_of",
           "launch_pending",
           "stage_lines", "takes_a_queue", "modes_taken", "launches_here",
           "target_flags"]
