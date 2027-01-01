"""A TRANSPORT CALCULATION THAT REUSES A FINISHED ONE
(`engines/transport-reuse.md`) -- the transport kind's description parts
``extension`` (:class:`Extension`) and ``reuse``: this module whole, the doors
`kind_table.REUSE_DOORS` lists, which prep, describe and launch ask.

DESCRIBED (*Describing it*): the finished calculation opened through the
calculation door, and the new one's three statement files written from its
records as they read now -- its description, template and job request --
through the one writer every describe takes (`describe.write_description`;
:func:`write_reusing`, asked by the kind's one describe,
`transport.describe`, which `molbuilder describe --reuses` and the
Transport tab's Describe both take).  The junction it will have -- the
finished calculation's, or a frame set whose frame 0 is that junction (*A
frame set of the same junction*, :func:`frame_set_refusal`) -- is one
answer (:func:`finished_junction`), checked at describe and taken, with
the finished calculation's pseudopotentials (:func:`carry_pseudos`), by
the first prep; until then every reader asks the one door for it
(`rung.junction_record`).  The tab's pick of a frame set asks
:func:`frame_set_of`, and a window fitted to the finished grid reads it
from :func:`finished_window`.

PREPARED AND LAUNCHED (*At prep*): at its prep, for each group it is to
prepare, in the ladder's order and before it is planned, whether the group
is **copied in** -- each member's newest run in the finished
calculation ended, holding every result this calculation describes, each
done, the same calculation as the deck this calculation renders for it
now, and every stage it takes inputs from copied in too -- or **prepared
here**, with what decided it, and for a rung of points prepared here the
points its first launch will take over (:func:`decide`); every run of a
group copied in, copied into the prep's plan (:func:`copy_in`); the
manifest that says it before anything is written (:class:`Reuse`); at a
rung of points' first launch, the points it takes over from the finished
calculation (:func:`takes_over`, :func:`take_into`); and what each
transmission point it computes shares with the finished point -- a rung
that runs once, its one point -- decided at prep, given it at every launch
that walks it (:func:`shared_into`, :func:`carry_shared`).

A door on floor 4.  Its prepared-and-launched half opens the finished
calculation through the calculation door, reads its runs through the run
doors -- their state (`continuation.points_state`, `continuation.read_run`,
`continuation.point_done`), and § 6.1's question through the gather's door
(`gather.ran_otherwise`) -- and writes only into the plan it is handed; its
described half writes the new calculation's folder.  The finished
calculation is never written.
"""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..calcdirs import RunPlace
from ..parse.fdf import read_deck
from ..runrecord import LaunchRecordError
from ..task import LOW_BIAS_APPROXIMATION, SELF_CONSISTENT
from ..jobset.points import rung_points_of
from .stages import point_key, run_folder_at
from .window import window_rung


class ReuseError(ValueError):
    """The folder ``--reuses`` names is not a transport calculation to
    reuse, or the new folder may not hold one that reuses it.  Nothing was
    written."""


def reused(raw, *, tree_root):
    """THE FINISHED CALCULATION a new one reuses -- ``raw`` its folder,
    from the projects tree's root or absolute inside it -- opened through
    the calculation door (`calculation.open`), and its folder tree-relative,
    as the new description's ``reuses`` records it.

    Refused (:class:`ReuseError`): a calculation in no projects tree
    (``tree_root`` ``None``); a folder outside the tree; one that is not a
    described calculation, in the door's words; one whose description does
    not read, in its reader's; another kind of calculation, in its
    description's words (`engines/transport-reuse.md`); one whose template its
    door or reader refuses, or that has none, in their words, since the new
    calculation is described from that template; one whose composition record
    does not read -- another schema's, a later one's -- in its reader's
    (`compose.read_provenance`, `engines/transport.md` § 1.1).  THE ONE DOOR
    every reuse opens a finished calculation through: `molbuilder describe
    --reuses`, the Transport tab's pick and its describe."""
    from .. import calculation
    from .compose import read_provenance
    from ..projects import OutsideRoot, address, at
    if tree_root is None:
        raise ReuseError(f"{raw} cannot be found: the calculation that "
                         f"reuses it is not inside a projects tree")
    root = Path(tree_root).expanduser().resolve()
    try:
        folder = at(raw, root)
    except OutsideRoot as exc:
        raise ReuseError(f"{raw}: {exc}") from exc
    try:
        calc = calculation.open(folder)
    except ValueError as exc:
        raise ReuseError(f"{raw}: {exc}") from exc
    if calc.task.calculation != "transport":
        raise ReuseError(
            f"{raw}: it is not a transport calculation (its "
            f"description says {calc.task.calculation!r}) -- a calculation "
            f"reuses a finished transport calculation"
            f".")
    # ITS TEMPLATE HELD AND READ: the new calculation is described from it
    # (`Calculation.held`).
    try:
        calc.held("template").template.read()
    except ValueError as exc:
        raise ReuseError(f"{raw}: {exc}") from exc
    try:
        read_provenance(calc.base)
    except ValueError as exc:
        raise ReuseError(f"{raw}: {exc}") from exc
    return calc, address(calc.base, root)


def frame_set_refusal(junction, frame_set, *, name: str,
                      citation: str) -> Optional[str]:
    """WHETHER ``frame_set``'S FRAME 0 IS ``junction``
    (`engines/transport-reuse.md` § 5, *A frame set of the same junction*) --
    ``None`` when it is, else the refusal, in words: ``junction`` the finished
    calculation's composed junction, ``name`` its folder's name; ``frame_set``
    the one ``citation`` composes.  Each in the user order, its frame 0, its
    labels the transport partition alone (`sort.PARTITION_LABELS`): the same
    atoms at the same places, the same cell and axes, the same partition, by
    the one rule two junctions are compared by (`compose.junction_difference`).
    The held set and every other label are not compared: no transport deck
    states them."""
    from .compose import junction_difference
    from .sort import PARTITION_LABELS

    def frame_0(struct):
        s = struct.restored().frame_at(0)
        return s.labels_only(PARTITION_LABELS)
    differs = junction_difference(frame_0(junction), frame_0(frame_set))
    if differs is None:
        return None
    return (f"{citation}: its first frame is not the junction {name} ran -- "
            f"{differs}.  A calculation that extends {name} uses its "
            f"junction, or a frame set whose first frame is that junction: "
            f"the same atoms in the same order at the same places, the same "
            f"cell and axes, the same L-electrode, R-electrode, bridge and "
            f"buffer.  A frame set of another "
            f"junction is a new calculation of its own, not an extension of "
            f"{name}.")


def frame_set_of(finished, citation: str, *, tree_root, composed=None):
    """THE FRAME SET A REUSE CITES IN THE FINISHED JUNCTION'S PLACE
    (`engines/transport-reuse.md` § 5, *A frame set of the same junction*):
    ``citation`` composed with the finished calculation's rename -- or
    ``composed``, already composed so -- and checked against the junction the
    finished calculation ran, as its record holds it
    (:func:`frame_set_refusal`).  Refused, :class:`ReuseError`: a record that
    does not read, in its reader's words; a citation that does not compose, in
    the composer's; a frame 0 that is another junction, by name.  THE ONE CHECK
    the writer and the Transport tab's pick ask."""
    from ..jobset.rung import citation_of
    from .compose import compose_junction, load_compose_record
    from .rung import compose_refusals
    why: List[str] = []
    try:
        ran = load_compose_record(
            finished.base, citation=citation_of(finished.task),
            tree_root=tree_root, why=why,
            swap_electrodes=finished.task.swap_electrodes)
    except compose_refusals() as exc:
        raise ReuseError(str(exc)) from exc
    if ran is None:
        raise ReuseError(
            f"{citation} is compared with the junction {finished.base.name} "
            f"ran, as its record holds it -- {'; '.join(why)}")
    if composed is None:
        try:
            composed = compose_junction(
                citation, tree_root=tree_root, engine=finished.task.engine,
                swap_electrodes=finished.task.swap_electrodes)
        except compose_refusals() as exc:
            raise ReuseError(str(exc)) from exc
    refused = frame_set_refusal(ran.junction, composed.junction,
                                name=finished.base.name, citation=citation)
    if refused:
        raise ReuseError(refused)
    return composed


def citing(task, junction: str):
    """``task`` -- a description reusing a finished calculation, made from
    its own -- citing ``junction`` in its junction's place
    (`engines/transport-reuse.md` § 5, *A frame set of the same junction*): its
    run id is its label and its citation, derived again (`run-identity.md`
    § 2); ``task`` itself for the junction it cites.  Whether ``junction`` is a
    frame set of it is the writer's question (:func:`write_reusing`)."""
    import dataclasses

    from ..jobset.rung import citation_of
    from ..kind_table import kind
    from ..task import derive_run
    if junction == citation_of(task):
        return task
    run = task.run
    return dataclasses.replace(
        task, slots={**task.slots,
                     kind(task.calculation).description.cites: junction},
        run=derive_run(run.name, junction, created=run.created,
                       stage_names=tuple(st.name for st in task.stages)))


def finished_junction(finished, citation: str, *, tree_root, why: list):
    """THE JUNCTION A CALCULATION THAT EXTENDS ``finished`` WILL HAVE, citing
    ``citation`` (`engines/transport-reuse.md`): the junction ``finished`` ran,
    as its record holds it -- or, ``citation`` naming another junction, the
    frame set of it cited in its place, composed and checked by the one check
    (:func:`frame_set_of`).  ``None``, with ``why``, when the finished
    calculation's record does not read: prep then composes the junction from
    its citation, and nothing it computed is reused.

    THE ONE ANSWER describe checks before it writes and prep writes at its
    first contact (`rung.junction_record`): refused, :class:`ReuseError`, a
    cited pair edited since the finished calculation was composed from it,
    by name (`compose.load_compose_record`), and a frame set whose frame 0
    is not the finished junction."""
    from ..jobset.rung import citation_of
    from .compose import load_compose_record
    from .rung import compose_refusals
    if citation != citation_of(finished.task):
        # A FRAME SET OF THE SAME JUNCTION, cited in its place.
        return frame_set_of(finished, citation, tree_root=tree_root)
    try:
        return load_compose_record(
            finished.base, citation=citation, tree_root=tree_root, why=why,
            swap_electrodes=finished.task.swap_electrodes)
    except compose_refusals() as exc:
        raise ReuseError(str(exc)) from exc


def write_reusing(desc, dest, finished, *, tree_root
                  ) -> Tuple[List[Path], list]:
    """``desc`` -- a transport description whose ``reuses`` names
    ``finished`` -- written into ``dest``: its three statement files, every
    one or none (`describe.write_description`).  The junction it will have
    is checked first, never written here: prep takes it at its first
    contact, with the finished calculation's pseudopotentials
    (:func:`finished_junction`, :func:`carry_pseudos`;
    `engines/transport-reuse.md` § 3, *Describing it*).  Answers what was
    written, and what the person is told, each at its weight (`issues.Issue`):
    why no junction can be taken, when the finished calculation's record does
    not read -- prep then composes it from its citation, as for any calculation
    -- a warning; the frame set cited in its place, information.

    Refused before anything is written: a cited pair edited since the
    finished calculation was composed from it, by name; a frame set whose
    frame 0 is not the finished junction, or compared with a finished
    junction whose record does not read, by name.  The folder is the
    describe's to refuse, as every describe refuses it -- one inside the
    finished calculation among them (`describe.refuse_described`)."""
    from ..describe import write_description
    from ..issues import Issue
    from ..jobset.rung import citation_of
    citation = citation_of(desc.task)
    ran = citation_of(finished.task)
    why: List[str] = []
    notes: list = []
    composed = finished_junction(finished, citation, tree_root=tree_root,
                                 why=why)
    if citation != ran:
        notes.append(Issue(
            "info", f"the junction is {citation}, its "
                    f"{composed.junction.n_frames} frame(s); its first frame "
                    f"is the first frame {finished.base.name} ran"))
    elif composed is None:
        notes.append(Issue(
            "warn", f"{finished.base.name} carries no record of its junction "
                    f"that reads -- {'; '.join(why)}; prep composes the "
                    f"junction again from its citation, and nothing "
                    f"{finished.base.name} computed is then reused: every "
                    f"stage runs here"))
    return write_description(desc, dest), notes


def carry_pseudos(struct, base: Path, reuses: str, *, plan,
                  say: bool = True) -> None:
    """AN EXTENSION'S PSEUDOPOTENTIALS ARE THE FILES ITS FINISHED RUNS READ
    (`engines/transport-reuse.md`): each species ``struct`` holds that the
    folder does not -- as the plan leaves it (`pseudos.PLANNED`) -- taken from
    the finished calculation ``reuses`` names, ``pseudos/``, into ``plan``,
    before any other source is asked; what it does not hold is the citation's
    or the library's, as for any calculation, and the folder still wins.
    ``say`` false plans them silently (:func:`decide`'s view, which copies
    nothing)."""
    from ..chemistry import species_order
    from ..projects import OutsideRoot, at, find_projects_root
    from ..pseudos import copy_pseudopotentials, psml_sources
    from ..runfiles import PSEUDO_DIR
    from ..siesta.seam import pseudo_dir
    root = find_projects_root(Path(base))
    try:
        lib = (at(reuses, root) / PSEUDO_DIR) if root is not None else None
    except OutsideRoot:
        lib = None
    if lib is None or not lib.is_dir():
        return
    want = [s for s, d in psml_sources(species_order(struct.elements),
                                       dest_dir=base).items() if d is None]
    held = [s for s, d in psml_sources(want, library=lib).items()
            if d is not None]
    if held:
        copy_pseudopotentials(held, lib, pseudo_dir(base, plan), plan=plan,
                              say=say)


def _fixed_rungs() -> List[str]:
    """THE RUNGS AN EXTENSION KEEPS (`engines/transport-reuse.md` § 4,
    *Extending it*): those that run once for every voltage -- the complement of
    `stages.per_point_rungs`, the seed and the leads -- whose values, with the
    shared ones, the finished calculation fixes.  The rule found in the
    ladder."""
    from .stages import TRANSPORT_STAGES, per_point_rungs
    return [s for s in TRANSPORT_STAGES if s not in per_point_rungs()]


def _finished_name(reuses: str) -> str:
    """The finished calculation the description's ``reuses`` names, by its
    folder's name -- what the records holding ``reuses`` call it."""
    return Path(reuses).name


def _shown(fbase: Path, folder) -> str:
    """A run, or a point of one, of the finished calculation in ``fbase``,
    as the manifest and the launch name it: the calculation's folder and
    the path below it."""
    return f"{fbase.name}/{Path(folder).relative_to(fbase)}"


@dataclass(frozen=True)
class Refused:
    """A change an extension does not take, in its words."""
    message: str


@dataclass(frozen=True)
class Extension:
    """AN EXTENSION OF A FINISHED TRANSPORT CALCULATION
    (`engines/transport-reuse.md` § 4, *Extending it*): what it keeps -- the
    shared values, the rungs that run once (:func:`_fixed_rungs`) with the
    finished calculation's own values, its voltages -- what it offers, and what
    each change offered re-runs.  THE ONE DOOR every surface draws the limits
    from and the Transport tab's Describe checks them by; the command line
    limits nothing and says what it reuses.
    """

    #: What :meth:`of` raises for a finished calculation that does not read
    #: -- the error a shared door catches, asking the kind's part for it
    #: (`kind_table.description_part`), never importing this module.
    Error = ReuseError
    #: The way to more voltages of a calculation whose device has run,
    #: running only what is new: an extension of it -- said beside a
    #: description that gives a stage that has run other points
    #: (`ready.changed_after_run`, `web/task-setup.md` § 8).
    WAY_ON = ("extend it on the Transport tab -- a new calculation that "
              "copies in every run that still answers and runs only what "
              "is new (`engines/transport-reuse.md` § 4)")
    #: What a change of a rung it offers means once that rung's runs are
    #: copied in or launched: they have run, so the change is said as for
    #: any stage that has run, never run again in this folder
    #: (`job-system.md`, *Changed after it ran*).
    ONCE_IT_HAS_RUN = ("Once they are, they have run: a change is said as "
                      "for any stage that has run, and its runs stay as "
                      "they ran.")
    reuses: str          # the finished calculation's folder, tree-relative
    finished: object     # its description (`task.Task`)
    #: WHAT ITS RUNS COMPUTED -- the treatment and the voltages its record
    #: names (`record.treatment_run`: as prep wrote them), never its
    #: description since (`job-system.md`, *Changed after it ran*).
    computed: Tuple[str, Tuple[float, ...]]

    @classmethod
    def of(cls, reuses: str, *, tree_root) -> "Extension":
        """The extension of the finished calculation ``reuses`` names
        (:func:`reused`'s refusals its own)."""
        calc, rel = reused(reuses, tree_root=tree_root)
        return cls.at(calc, rel)

    @classmethod
    def at(cls, calc, rel: str) -> "Extension":
        """The extension of the finished calculation ``calc``, as
        :func:`reused` opened it, its folder ``rel`` tree-relative."""
        from .record import treatment_run
        treatment, volts = treatment_run(calc)
        return cls(reuses=rel, finished=calc.task,
                   computed=(treatment, tuple(volts)))

    @property
    def name(self) -> str:
        """The finished calculation, by its folder's name."""
        return _finished_name(self.reuses)

    @property
    def fixed(self) -> List[str]:
        return _fixed_rungs()

    @property
    def said(self) -> str:
        """What every surface says of a value it keeps, and the way out."""
        return (f"fixed by {self.name}: an extension copies in the runs "
                f"every voltage stands on, computed with these values -- to "
                f"change them, start a new calculation from this junction "
                f"on the Transport tab")

    @property
    def says(self) -> Dict[str, str]:
        """WHAT EACH CONTROL SAYS, whole sentences every surface draws as
        they are (`engines/transport-reuse.md` § 4, *Extending it*, its table):
        the bias list -- the voltages the finished calculation computed -- the
        treatment, by the one it ran (:attr:`computed`), the window, the shared
        values, and each rung: one it keeps, :attr:`said`; one it offers, what
        a change there re-runs; and ``fixed``, the short form a kept row is
        marked with."""
        from ..units import volts_words
        from .stages import DEVICE_RUNG
        ran, computed = self.computed
        volts = ", ".join(volts_words(v) for v in computed)
        treatment = {
            SELF_CONSISTENT: (
                f"The low-bias approximation instead runs the device and the "
                f"transmission once, at 0 V -- {self.name}'s 0 V results on "
                f"its first frame, copied in -- every voltage's current "
                f"taken from that T(E)."),
            LOW_BIAS_APPROXIMATION: (
                "Self-consistent instead runs the device and the "
                "transmission at every voltage, each its own "
                "self-consistent point, the 0 V ones taken over."),
        }.get(str(ran), (
            f"{self.name} computed one voltage, so the treatment decides "
            f"what a voltage added runs: self-consistent, its device point "
            f"and its transmission point; the low-bias approximation, "
            f"nothing while the window reaches it."))
        out = {
            "bias": (f"{self.name} computed {volts}.  A voltage you keep is "
                     f"taken over from it; one you add runs its device point "
                     f"(self-consistent) and its transmission point -- "
                     f"under the low-bias approximation, nothing while the "
                     f"window reaches it; one you remove is left behind."),
            "treatment": treatment,
            "window": ("A wider or finer window re-runs the transmission at "
                       "the new energies only -- the finished ones are "
                       "shared exactly."),
            "shared": f"The values {self.name} ran with -- {self.said}.",
            "fixed": f"fixed by {self.name}",
            DEVICE_RUNG: ("A change here, before its runs are copied in or "
                          "launched, re-runs every device point, and the "
                          f"transmission on it.  {self.ONCE_IT_HAS_RUN}"),
            window_rung(): ("A change here, before its runs are copied in "
                            "or launched, re-runs the whole transmission, "
                            f"every point.  {self.ONCE_IT_HAS_RUN}"),
        }
        for rung in self.fixed:
            out[rung] = f"{self.said[0].upper()}{self.said[1:]}."
        return out

    def own(self, rung: str) -> Dict[str, object]:
        """The finished calculation's own values of ``rung``."""
        return _own(self.finished, rung)

    def fixes(self, *, surface: str, rung: Optional[str]) -> bool:
        """Whether a field of ``surface`` -- the shared panel, or ``rung``'s
        tab -- is one it keeps."""
        return surface == "shared" or rung in self.fixed

    def locked(self, field: Dict[str, object], *,
               rung: Optional[str]) -> Dict[str, object]:
        """A KEPT FIELD, DRAWN AT THE VALUE THE FINISHED CALCULATION RAN
        WITH (the form's ``locked``): ``rung``'s own value, else the
        template's stated one, else the default it runs; whose; ``chosen``
        -- whether a person chose it (the rung's own value, or one the
        template says is the person's), which a new calculation from the
        junction starts from; and ``blank`` -- nobody gave it a value (a
        default, or a cited value the person emptied), which that new
        calculation keeps blank, not cited anew."""
        own = self.own(rung) if rung else {}
        name = field["name"]
        if name in own:
            value, chosen = own[name], True
        elif "value" in field:
            value, chosen = field["value"], field.get("source") == "person"
        else:
            value, chosen = field.get("default"), False
        return {"value": value, "why": f"the value {self.name} ran with",
                "of": self.name, "chosen": chosen,
                "blank": name not in own and "value" not in field}

    def refusal(self, task, *,
                shared: Optional[Dict[str, object]] = None
                ) -> Optional[Refused]:
        """What of the description ``task`` it does not take, or ``None``,
        at the Transport tab's Describe, each change measured against the
        finished calculation's description it is made from: its rename or
        its label changed; a kept rung's values changed; a shared value
        chosen (``shared``, the panel's).  The voltages are the person's to
        add or remove (`engines/transport-reuse.md` § 6, *A narrower
        question*).  The junction -- the finished one, or a frame set of it --
        is the writer's to check (:func:`frame_set_of`,
        `engines/transport-reuse.md`).  Once described, the extension is a
        calculation like any: a stage copied in that its description then gives
        otherwise is said, as any stage that has run
        (`ready.changed_after_run`)."""
        ref = self.finished
        for what, now, was in (
                ("the electrodes' rename (swap_electrodes)",
                 task.swap_electrodes, ref.swap_electrodes),
                ("the label", task.label, ref.label)):
            if now != was:
                return Refused(f"{what} is {self.said}")
        for rung in self.fixed:
            if _own(task, rung) != _own(ref, rung):
                return Refused(f"{rung}'s values are {self.said}")
        if shared:
            return Refused(f"the shared values are {self.said}")
        return None

    def to_wire(self) -> Dict[str, object]:
        """Its wire form -- what the describe door and the folder answer
        serve whole: the rungs it keeps, what each control says
        (:attr:`says`), and the rung whose window a fit is written into
        (`transport.window.window_rung`)."""
        return {"reuses": self.reuses, "name": self.name,
                "fixed": self.fixed, "says": self.says,
                "window": window_rung()}


def _own(task, rung: str) -> Dict[str, object]:
    """``task``'s own values of ``rung``."""
    return next((dict(st.overrides) for st in task.stages
                 if st.name == rung), {})


# --------------------------------------------------------------------- #
# PREPARED AND LAUNCHED: the finished calculation's runs copied in or taken
# over (`decide`, `copy_in`, `takes_over`, `take_into`), and what a point
# shares with it (`shared_into`, `carry_shared`).
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class Copy:
    """One run of the finished calculation, copied in."""
    stage: str
    #: the finished calculation's run, and where it lands here
    source: Path
    run: Path
    #: the finished run, as the manifest names it: the finished
    #: calculation's folder and the run in it
    shown: str
    #: what its ``.copied-from`` names, tree-relative (:func:`origin`)
    copied_from: str
    #: how it ended, the status door's words
    ended: str
    #: what is copied, in bytes, and the engine's scratch left behind, by
    #: the folder it lies in
    size: int
    left: Tuple[str, ...] = ()
    #: A RE-LAID COPY (`engines/transport-reuse.md` § 6, *A group copied in*):
    #: each result this calculation describes, ``(its folder in the finished
    #: run, where this calculation keeps it -- a point's place, "" for the
    #: run's own folder -- and what its `.copied-from` names)``; none for a run
    #: copied whole
    points: Tuple[Tuple[Path, str, str], ...] = ()
    #: ...AND WHAT EACH WAS GIVEN AND CONTINUED FROM: ``(its folder here,
    #: ((filename, the run it came from), ...), the run it continued from or
    #: None)``, each run named where this calculation keeps it
    #: (:func:`_laid_here`) -- the run of points' own record among them
    given: Tuple[Tuple[Path, Tuple[Tuple[str, str], ...], Optional[str]],
                 ...] = ()
    #: the results the run holds that this calculation does not describe,
    #: in words -- copied with it, never read, or, re-laid, left behind
    unasked: Tuple[str, ...] = ()
    #: RE-LAID, the run its launch record says it continued from, where
    #: this calculation keeps it -- or ``None``, kept nowhere here
    continued_from: Optional[str] = None


@dataclass(frozen=True)
class Take:
    """One point of the finished calculation, taken over by a rung of points
    at its first launch."""
    #: this calculation's point
    point: object
    #: the finished point's folder, as the manifest names it, and the point
    #: that computed it (:func:`origin`) -- what the run's index names it
    #: taken over from (``taken_from``)
    source: Path
    shown: str
    taken_from: str


@dataclass(frozen=True)
class Takes:
    """What a rung of points prepared here takes over at its first launch,
    from the finished calculation's newest run of it (``run``, as the
    manifest names it), and what it walks -- ``why`` each point the finished
    calculation holds is walked, in words, once each."""
    stage: str
    #: the finished calculation, as the description's ``reuses`` names it
    reuses: str
    run: str
    taken: Tuple[Take, ...]
    walked: Tuple[object, ...]
    why: Tuple[str, ...] = ()

    @cached_property
    def _taken_keys(self) -> frozenset:
        return frozenset(point_key(t.point) for t in self.taken)

    def covers(self, pt) -> bool:
        """Whether this calculation's point ``pt`` is one taken over --
        matched by its frame and its voltage (:func:`point_key`)."""
        return point_key(pt) in self._taken_keys

    def said(self) -> str:
        """Its words at the launch, beside the walk's own: the points taken
        over and from what run, and why each point the finished calculation
        holds runs here, as the manifest said it at prep."""
        from ..runrecord import took_over_said
        return ((took_over_said([t.point.words() for t in self.taken],
                                self.run) + "; " if self.taken else "")
                + (f"not taken over from {_finished_name(self.reuses)}: "
                   f"{'; '.join(self.why)}; " if self.why else ""))

    def refusal(self) -> str:
        """Why its first launch has nothing to run -- every point is one
        the finished calculation computed the same -- and that a prep of its
        group copies it in; the launch adds the ways on."""
        return (f"every point is one {self.run} computed the same, so its "
                f"first launch has nothing to run -- prepare its group again, "
                f"and it is copied in")

    def line(self) -> str:
        from ..runrecord import took_over_said
        took = (took_over_said([t.point.words() for t in self.taken],
                               self.run)
                if self.taken else took_over_said(["no point"]))
        walks = (f"walks {', '.join(p.words() for p in self.walked)}"
                 if self.walked else "walks none")
        if self.taken and not self.walked:
            # EVERY RESULT HELD THERE, the run then still going: prepared
            # again once it ends, the stage is copied in
            # (`engines/transport-reuse.md` § 6, *A narrower question*) -- its
            # launch refuses, in its words.
            walks += (" -- nothing is left to run: prepare it again once "
                      f"{self.run} has ended, and it is copied in")
        return f"{self.stage}: {took}; {walks}"


@dataclass(frozen=True)
class Decision:
    """One group: copied in, its runs; or prepared here, why, what its rungs
    of points will take over, and what each transmission point it walks
    shares (``energies``, its words).  ``contours`` are the energies each
    transmission point's deck computes where it is not its window whole --
    ``(stage, point key, Contours)`` (`transport.energies`)."""
    number: int
    members: Tuple[str, ...]
    copies: Tuple[Copy, ...] = ()
    why: Tuple[str, ...] = ()
    takes: Tuple[Takes, ...] = ()
    energies: Tuple[str, ...] = ()
    contours: Tuple[tuple, ...] = ()
    #: what the first launch of its transmission copies into its points'
    #: ``shared/``, in bytes
    shares: int = 0
    #: A RESULT THE FINISHED CALCULATION DID NOT FINISH, warned of: for each
    #: member whose newest run there ended holding one, the warning
    #: (:func:`_unfinished`)
    unfinished: Tuple[str, ...] = ()

    @property
    def copied(self) -> bool:
        return bool(self.copies)


@dataclass(frozen=True)
class Reuse:
    """THE MANIFEST -- what this calculation copies, and what it runs: one
    answer, composed once by prep's question (:func:`decide`), shown
    wherever a prep is asked about and kept in `STAGE-PLAN.md` and the
    ledger (`engines/transport-reuse.md` § 7, *The manifest*)."""
    #: the finished calculation, as the description's ``reuses`` names it
    reuses: str
    groups: Tuple[Decision, ...]

    @property
    def name(self) -> str:
        return _finished_name(self.reuses)

    def copied(self, number: int) -> bool:
        return any(d.number == number and d.copied for d in self.groups)

    def copies_of(self, stage: str) -> Tuple[Copy, ...]:
        return tuple(c for d in self.groups for c in d.copies
                     if c.stage == stage)

    def contours_for(self, stage: str) -> dict:
        """What each of ``stage``'s points computes, by its key, where it is
        not its window whole -- what its prep renders into its deck."""
        return {key: c for d in self.groups for st, key, c in d.contours
                if st == stage}

    def lines(self, base, *, preview: bool = False) -> List[str]:
        """The manifest in words, one group after another in the ladder's
        order, then the totals -- a preview's said as what it would do."""
        from ..units import size_words
        base = Path(base)
        out = [f"reuses {self.reuses} -- what this calculation "
               f"{'would copy' if preview else 'copies'}, and what it runs"]
        copies = [c for d in self.groups for c in d.copies]
        width = max((len(", ".join(d.members)) for d in self.groups),
                    default=0)
        w_run = max((len(str(c.run.relative_to(base))) for c in copies),
                    default=0)
        w_from = max((len(c.shown) for c in copies), default=0)
        for d in self.groups:
            head = f"  group {d.number}  {', '.join(d.members):<{width}}  "
            if d.copied:
                out.append(head + ("would be copied in" if preview
                                   else "copied in"))
                for c in d.copies:
                    left = (f"  ({', '.join(c.left)} left behind)"
                            if c.left else "")
                    if c.unasked:
                        left += (f"  ({', '.join(c.unasked)}: not asked "
                                 f"here -- "
                                 + ("left behind)" if c.points
                                    else "copied with it, never read)"))
                    out.append(f"           "
                               f"{str(c.run.relative_to(base)):<{w_run}}  <-  "
                               f"{c.shown:<{w_from}}  {c.ended}  "
                               f"{size_words(c.size)}{left}")
            else:
                out.append(head + ("would be prepared here -- " if preview
                                   else "prepared here -- ") + d.why[0])
                out.extend(f"           {w}" for w in d.why[1:])
                for t in d.takes:
                    out.append(f"           at its first launch, {t.line()}")
                    out.extend(f"             {w}" for w in t.why)
                if d.energies:
                    out.append("           its energies:")
                    out.extend(f"             {w}" for w in d.energies)
            out.extend(f"           warning: {w}" for w in d.unfinished)
        size = sum(c.size for c in copies)
        shares = sum(d.shares for d in self.groups)
        if size or shares:
            out.append(f"  {'would copy now' if preview else 'copied now'}: "
                       f"{size_words(size)}"
                       + (f" -- the transmission's first launch copies "
                          f"{size_words(shares)} into its points' shared/"
                          if shares else "")
                       + f" -- the next save "
                         f"{'would store' if preview else 'stores'} it again: "
                         f"{size_words(size + shares)}")
        return out


def tree_of(base) -> Path:
    """THE PROJECTS TREE the calculation in ``base`` lies in -- where the
    finished calculation it reuses, and what that holds, is found
    tree-relative (`engines/transport-reuse.md`) -- refused by name
    (:class:`ReuseError`) for a folder in none."""
    from ..projects import find_projects_root
    root = find_projects_root(Path(base))
    if root is None:
        raise ReuseError(f"{base} is not inside a projects tree, so what it "
                         f"reuses cannot be found")
    return Path(root).resolve()


def finished_of(calc):
    """``(the finished calculation, why)`` -- the calculation ``calc``'s
    description reuses, opened through the one door that opens it
    (:func:`reused`: inside the tree, a transport calculation
    whose description reads); ``(None, why)`` when its folder is not there
    or that door refuses it, every group then prepared here, saying so."""
    try:
        root = tree_of(calc.base)
    except ReuseError as exc:
        return None, str(exc)
    from ..projects import OutsideRoot, at
    try:
        there = at(calc.task.reuses, root).is_dir()
    except OutsideRoot as exc:
        return None, f"{calc.task.reuses}: {exc.reason}"
    if not there:
        return None, f"{calc.task.reuses} is not there"
    try:
        return reused(calc.task.reuses, tree_root=root)[0], None
    except ReuseError as exc:
        return None, str(exc)


def origin(base, folder) -> str:
    """THE COMPUTATION ``folder`` HOLDS -- a run, or a point of a run of
    points, of the calculation in ``base`` -- tree-relative: for a point
    taken over, the point that computed it, its run's index's
    ``taken_from`` (`execution/runs-of-points.md` § 2.3: a point of this
    calculation -- whose own origin it is, a copy's included -- or one of a
    finished calculation, tree-relative); else the run or point it is a
    copy of (`runrecord.copied_of`: a run copied in, a point of one); else
    itself.  Two folders hold the same computation exactly when their
    origins are one -- what a point taken over is matched by, and what a
    copy's ``.copied-from`` says, one hop: a point read in a calculation
    and in one that copied it in whole has one origin."""
    from ..projects import address
    from ..runpoints import point_taken_from, taken_from_folder
    from ..runrecord import copied_of
    taken = point_taken_from(base, folder)
    if taken is not None:
        here = taken_from_folder(base, taken)
        return origin(base, here) if here is not None else taken
    said = copied_of(base, folder)
    return said or address(folder, tree_of(base))


def _words(pt) -> str:
    """A point in words -- a rung that runs once, its 0 V point
    (`stages.Point.words`)."""
    from .stages import Point
    return (pt or Point()).words()


def _newest(calc, stage: str) -> Optional[Path]:
    """``stage``'s newest run in ``calc``."""
    from ..jobset.materialize import latest_attempt
    return latest_attempt(calc.home(stage).dir)


def decide(calc, numbers: Sequence[int]) -> Optional[Reuse]:
    """THE QUESTION, of each group ``numbers`` names, in the ladder's order
    (`engines/transport-reuse.md` § 6, *At prep*) -- ``None`` for a calculation
    that reuses nothing, or a prep that asks it of no group (a launched group
    prepared again for its job request is not asked).  A group's upstream is
    answered first: copied in by this decision, or by an earlier prep (its
    newest run a copy, :func:`_member`) -- and a rung of points an earlier prep
    prepared and no launch has sent, by the points its first launch will take
    over.  For a rung of points prepared here, the points its first launch will
    take over -- its inputs as they will be: copied in, or taken over by the
    rung upstream (:func:`_takes_over`); and what each transmission point it
    computes shares -- a rung that runs once, its one point, the run itself.
    Nothing is written.  A record of a run that does not read
    -- a `.copied-from`, a `.gathered-from`, a launch record -- refuses, in
    its reader's words (:class:`PrepError`), as the gather's does
    (`job-system.md` R-L21)."""
    from ..jobset.errors import PrepError
    if not calc.task.reuses or not numbers:
        return None
    try:
        with _as_its_first_prep_leaves_it(calc):
            return _decided(calc, numbers)
    except LaunchRecordError as exc:
        raise PrepError(str(exc)) from None


@contextmanager
def _as_its_first_prep_leaves_it(calc):
    """THE FOLDER AS ITS FIRST PREP WILL LEAVE IT, while the question is
    asked (`engines/transport-reuse.md` § 3, *Describing it*): the decks it
    renders now are the decks that prep renders, which read the
    pseudopotentials the finished runs read -- taken in by
    :func:`carry_pseudos` into a plan of the question's own, never written,
    read through the planned view every pseudopotential reader asks
    (`pseudos.PLANNED`).  A prep already planning keeps its own view."""
    from ..jobset.planned import Plan
    from ..pseudos import PLANNED
    from .rung import junction_record
    if PLANNED.get() is not None:
        yield
        return
    plan = Plan()
    composed = junction_record(calc)[0]
    if composed is not None:
        carry_pseudos(composed.junction, Path(calc.base), calc.task.reuses,
                      plan=plan, say=False)
    scope = PLANNED.set(plan)
    try:
        yield
    finally:
        PLANNED.reset(scope)


def _decided(calc, numbers: Sequence[int]) -> Reuse:
    """:func:`decide`'s answer, its records read."""
    from .gather import ReadOnce
    from ..jobset.materialize import ever_launched
    from .rung import junction_record
    from .stages import described_points
    finished, gone = finished_of(calc)
    if finished is not None:
        composed, said, _root = junction_record(calc)
        if composed is None:
            # NO JUNCTION THIS CALCULATION HAS OR WILL HAVE from the
            # finished one -- its record here no longer this citation's or
            # rename's, or the finished calculation's not reading: composed
            # anew at this prep, every rung another calculation (§ 1.2).
            finished, gone = None, ("this calculation's junction is "
                                    "composed anew at this prep -- "
                                    + "; ".join(said))
    once = ReadOnce(calc, as_prepared=False)
    copied: set = set()
    #: each rung of points prepared and not launched, the origin of each
    #: point it will take over, by the point's key -- what the rungs after
    #: it are given.
    forecast: Dict[str, Dict[Tuple[int, float], str]] = {}

    def given_to(st) -> Callable:
        return lambda pt: _forecast(calc, finished, st, pt, copied, forecast,
                                    once=once)

    def takes(st, points) -> Takes:
        t = _takes_over(calc, finished, st, points, once=once,
                        inputs=given_to(st))
        forecast[st] = {point_key(x.point): x.taken_from for x in t.taken}
        return t
    out: List[Decision] = []
    asked = set(numbers)
    for n in calc.held("request").request.numbers:
        if n > max(asked):
            break
        members = tuple(calc.request.members(n))
        if n not in asked:
            # A GROUP AN EARLIER PREP PREPARED: its rungs of points no
            # launch has sent take their points over at their first launch.
            for st in (members if finished is not None else ()):
                points = once.points(st)
                job = calc.job(st)
                if points and job is not None and not ever_launched(calc,
                                                                    job):
                    takes(st, points)
            continue
        if finished is None:
            out.append(Decision(n, members, why=(gone,)))
            continue
        copies: List[Copy] = []
        why: List[str] = []
        unfinished = tuple(w for w in (_unfinished(finished, st)
                                       for st in members) if w)
        for st in members:
            try:
                got, said = _member(calc, finished, st, once, copied)
            except LaunchRecordError as exc:
                got, said = [], [f"{st}: {exc}"]
            copies.extend(got)
            why.extend(said)
        if not why:
            copied.update(members)
            out.append(Decision(n, members, copies=tuple(copies),
                                contours=tuple(_rendered(calc, members,
                                                         once)),
                                unfinished=unfinished))
            continue
        rungs, energies, contours, shares = [], [], [], 0
        for st in members:
            points = described_points(calc.task, st, frames=once.frames())
            if points:
                t = takes(st, points)
                rungs.append(t)
                taken, walked = [x.point for x in t.taken], t.walked
            else:
                # A RUNG THAT RUNS ONCE takes nothing over -- copied in with
                # its group, or run here: its one point, the run itself.
                taken, walked = [], (None,)
            if st != window_rung():
                continue
            # A POINT TAKEN OVER renders the finished point's own contours
            # (`engines/transport-reuse.md` § 8, *is that point*); one walked
            # shares what it can.
            contours += _rendered(calc, (st,), once, only=taken)
            for pt in walked:
                c, said = _share(calc, finished, pt, once, given_to(st)(pt))
                energies.append(said)
                if c is not None:
                    contours.append((st, point_key(pt), c))
                    shares += _shared_size(calc, c)
        out.append(Decision(n, members, why=tuple(why), takes=tuple(rungs),
                            energies=tuple(energies),
                            contours=tuple(contours), shares=shares,
                            unfinished=unfinished))
    return Reuse(calc.task.reuses, tuple(out))


def launched_contours(calc, stage: str) -> Optional[dict]:
    """What each point of a LAUNCHED ``stage`` computes where it is not its
    window whole, by its key (:func:`point_key`), as the decks its prep
    wrote record it -- never decided again (`engines/transport-reuse.md`);
    ``None`` for a calculation that reuses nothing or a stage that shares
    nothing.  A rung that runs once is its one point, the stage's own
    folder."""
    if stage != window_rung() or not calc.task.reuses:
        return None
    from .energies import Contours
    from .stages import point_folders
    job = calc.job(stage)
    out = {}
    for d, pt in (point_folders(calc.home(stage).dir,
                                rung_points_of(calc, stage))
                  or [(calc.home(stage).dir, None)]):
        deck = d / job.script
        c = (Contours.of_deck(read_deck(deck)) if deck.is_file() else None)
        if c is not None:
            out[point_key(pt)] = c
    return out


def _rendered(calc, members, once, *, only=None) -> List[tuple]:
    """The contours each point of ``members``' transmission renders now --
    a point whose grid is the finished point's own renders that point's
    (:func:`that_point`) -- read back from its deck rendered now
    (`gather.ReadOnce`); ``only`` those points.  A rung that runs once is
    its one point, the run itself."""
    from .energies import Contours
    from .stages import described_points
    out = []
    if window_rung() not in members:
        return out
    for pt in (only if only is not None else described_points(
            calc.task, window_rung(), frames=once.frames())
               or (None,)):
        c = Contours.of_deck(once.deck(window_rung(), pt))
        if c is not None:
            out.append((window_rung(), point_key(pt), c))
    return out


def finished_window(finished) -> Tuple[float, float, int]:
    """THE FINISHED GRID a window is fitted to (`engines/transport-reuse.md`):
    the grid the finished calculation's newest transmission run computed at its
    first point done, as its deck states it -- its window's ends and count, the
    numbers tbtrans computed its energies from, or, a point that shared
    energies, the grid its record describes (`transport.energies.deck_window`).
    :class:`ValueError` when it holds none done."""
    from ..runs import run_of
    from .energies import deck_window
    said = ""
    for pt in (rung_points_of(finished, window_rung()) or (None,)):
        src, _run, why = _finished_point(finished, window_rung(), pt)
        said = said or why or ""
        run = run_of(src) if src is not None else None
        window = (deck_window(read_deck(run.deck))
                  if run is not None and run.deck is not None else None)
        if window is not None:
            return window
    raise ValueError(
        f"{Path(finished.base).name} holds no transmission point done"
        + (f" -- {said}" if said else "")
        + " -- a window is fitted to the energies its transmission computed")


def _shared_files(src: Path, label: str) -> List[Path]:
    """WHAT A SHARING POINT'S ``shared/`` HOLDS of the finished point in
    ``src`` (`engines/transport-reuse.md`) -- what the readers read of it
    (`model/parse.md` § 5e): its data files, each with its kept reading when
    there is one, and TBtrans's k-averaged text files; ``[]`` for a folder not
    there."""
    from ..parse.engines.tbtrans import averaged_files
    from ..parse.engines.tbtrans_nc import data_files, digest_of
    from .transiesta import LEAD_NAMES, LEAD_PAIR
    if not src.is_dir():
        return []
    out: List[Path] = []
    for nc in data_files(src, label).values():
        out.append(nc)
        if digest_of(nc).is_file():
            out.append(digest_of(nc))
    for got in averaged_files(src, label, pair=LEAD_PAIR,
                              leads=tuple(LEAD_NAMES)).values():
        for where in got.values():
            out += (list(where.values()) if isinstance(where, dict)
                    else [where])
    return out


def _shared_size(calc, contours) -> int:
    """What a point's ``shared/`` will hold, in bytes: the finished point's
    files (:func:`_shared_files`) and its own ``shared/``
    (:func:`shared_into`)."""
    from .energies import SHARED_DIR
    from ..projects import at
    src = at(contours.source, tree_of(calc.base))
    files = (_shared_files(src, calc.task.label)
             + (_files(src / SHARED_DIR) if (src / SHARED_DIR).is_dir()
                else []))
    return sum(f.stat().st_size for f in files)


def that_point(calc, pt, cfg):
    """A TRANSMISSION POINT WHOSE GRID IS THE FINISHED POINT'S OWN -- every
    energy that point holds, its own and those it shared, and no other --
    IS THAT POINT (`engines/transport-reuse.md`): its deck renders the finished
    point's contours, the ones that point's deck records, so it is the same
    calculation.  ``None`` for a point whose finished point is not done
    (`_finished_point`), computed its window whole, or another grid; ``cfg`` is
    the point's config, its window's; a rung that runs once, its one point
    (``None``), the run itself."""
    from .energies import grid, same_grid, sharing_of
    if not calc.task.reuses:
        return None
    finished, _gone = finished_of(calc)
    # THE FINISHED POINT, DONE (`_finished_point`): a point not done holds
    # no energy of its own to be.
    src = (_finished_point(finished, window_rung(), pt)[0]
           if finished is not None else None)
    c = sharing_of(src) if src is not None and src.is_dir() else None
    if c is None:
        return None
    return c if same_grid(grid(*_window(cfg)), grid(*c.window)) else None


def _window(cfg) -> Tuple[float, float, int]:
    """A transmission point's window, from its config: its ends and its
    number of energies, the items the catalogue names
    (`transport.window.WINDOW_ITEMS`)."""
    from .window import WINDOW_ITEMS
    lo, hi, n = (getattr(cfg, k) for k in WINDOW_ITEMS)
    return float(lo), float(hi), int(n)


#: A TBtrans energy block of a deck -- ``TBT.Contours`` and each
#: ``TBT.Contour.<name>`` -- whole, as fdf spells a label, in any case.
_ENERGY_BLOCK = re.compile(
    r"^[ \t]*%block[ \t]+(TBT\.Contours?(?:\.\S+)?)[ \t]*\n.*?"
    r"^[ \t]*%endblock[ \t]+\1[ \t]*$\n?", re.M | re.S | re.I)

def _with_energies(text: str, energies_of: str) -> str:
    """``text`` with its TBtrans energy blocks taken out and those of
    ``energies_of`` put in -- a deck rendered with the finished point's
    contours in place of its own (`engines/transport-reuse.md`)."""
    return (_ENERGY_BLOCK.sub("", text) + "\n"
            + "\n".join(m.group(0) for m in
                        _ENERGY_BLOCK.finditer(energies_of)))


def _share(calc, finished, pt, once, mine) -> Tuple[object, str]:
    """``(its contours, its words)`` -- WHETHER A TRANSMISSION POINT
    WALKED HERE SHARES ENERGIES with the finished point
    (`engines/transport-reuse.md`): the finished calculation's newest
    transmission run holds it done; it is given what that point was given
    (``mine``, each file's origin); its deck rendered now, with the finished
    point's contours in place of its own, is the same engine input; and the two
    grids hold energies in common, the new one adding at least one.  The
    contours ``None`` when it shares none, its words saying why."""
    from ..deck_record import same_calculation
    from ..runs import run_of
    from .energies import (deck_window, grid, held,
                                      shared_contours)
    words = f"{_words(pt):<6}"
    fbase = Path(finished.base)
    src, newest, why = _finished_point(finished, window_rung(), pt)
    if src is None:
        return None, (f"{words} shares none -- "
                      + (why or f"the finished calculation holds no "
                                f"{_words(pt)} point"))
    shown = _shown(fbase, src)
    if not _given_the_same(finished, newest, src, mine):
        return None, (f"{words} shares none -- it is not given what "
                      f"{shown} was given")
    now = once.deck(window_rung(), pt)
    ran = read_deck(run_of(src).deck)
    differs = same_calculation(calc.task.engine, ran,
                               _with_energies(now, ran))
    if differs:
        return None, (f"{words} shares none -- it is another calculation "
                      f"than {shown}: {'; '.join(differs)}")
    window = deck_window(now)
    theirs = held(src, calc.task.label)
    tree = tree_of(fbase)
    from ..projects import address
    c = shared_contours(grid(*window), theirs, window=window,
                        source=address(src, tree))
    asked = (f"{window[0]:g}…{window[1]:g} eV at {window[2]} points")

    def offer() -> str:
        # THE WINDOW AT THE SAME SPACING THAT WOULD SHARE ALL, the person's
        # to take or leave (`transport.window.fitted`) -- beside a grid that
        # keeps fewer than every finished energy.
        from .window import fitted
        try:
            fit = fitted(deck_window(ran), window[0], window[1])
        except ValueError:
            return ""
        return (f"; fitted to the finished grid: {fit.emin:.5f}…"
                f"{fit.emax:.5f} eV at {fit.points} points, holding all "
                f"{fit.kept}")
    if c is not None:
        return c, (f"{words} shares {c.held} of {window[2]} energies with "
                   f"{shown} -- computes {c.computed} here"
                   + (offer() if c.held < len(theirs) else ""))
    from .energies import in_common
    if not in_common(grid(*window), theirs):
        return None, (f"{words} shares none -- {asked} holds none of "
                      f"{shown}'s {len(theirs)}{offer()}")
    return None, (f"{words} shares none -- every energy of {asked} is one "
                  f"{shown} holds: it asks a narrower question, and computes "
                  f"its {window[2]} again")


def _finished_point(finished, stage: str, pt):
    """``(the finished point's folder, its run, why)`` -- ``stage``'s newest
    run in the finished calculation at ``pt``, done, ``why`` ``None`` -- or
    ``(None, run, why)``: the newest run named and what it is instead, in
    the done-door's words (`continuation.point_done`); ``why`` ``None`` for a
    point the finished calculation does not hold."""
    from ..runrecord import launch_record
    from ..jobset.continuation import point_done
    fbase = Path(finished.base)
    names = finished.home(stage).names
    newest = _newest(finished, stage)
    if newest is None:
        return None, None, f"{fbase.name} holds no run of {stage}"
    shown = _shown(fbase, newest)
    try:
        launch = launch_record(newest)
    except LaunchRecordError as exc:
        return None, newest, f"{shown}: {exc}"
    if launch is None:
        return None, newest, f"{shown} was never launched"
    src = run_folder_at(rung_points_of(finished, stage), newest, pt,
                        rung=stage, downstream=False)
    if src is None:
        return None, newest, None
    ok, why = point_done(finished, stage, newest, src, pt, names)
    if not ok:
        return None, newest, (f"{_shown(fbase, src)} is "
                              f"short of done -- {why}")
    return src, newest, None


def _forecast(calc, finished, stage: str, pt, copied: set,
              forecast, *, once) -> Dict[str, Optional[str]]:
    """What ``stage``'s point ``pt`` will be given by the rungs upstream at
    its first launch, by each file's origin (:func:`origin`): from a rung
    copied in by this decision, the finished run it copies; from a rung
    launched here, its newest run; from a rung of points prepared here, the
    point it will take over -- ``None`` for one it computes here.  ``once``
    is what the decision reads for all its groups (`gather.ReadOnce`)."""
    from .stages import inputs_of
    out: Dict[str, Optional[str]] = {}
    for upstream, filename in inputs_of(calc.task, stage):
        if upstream in copied:
            run = _newest(finished, upstream)
            at = (run_folder_at(rung_points_of(finished, upstream), run, pt,
                                rung=upstream, downstream=True)
                  if run is not None else None)
            out[filename] = (origin(finished.base, at) if at is not None
                             else None)
        elif upstream in forecast:
            out[filename] = forecast[upstream].get(point_key(pt))
        else:
            run = _newest(calc, upstream)
            at = (run_folder_at(once.points(upstream), run, pt,
                                rung=upstream, downstream=True)
                  if run is not None else None)
            out[filename] = (origin(calc.base, at) if at is not None
                             else None)
    return out


def _member(calc, finished, stage: str, once, copied: set
            ) -> Tuple[List[Copy], List[str]]:
    """``(its runs, copied; [])`` when ``stage`` is copied in, else ``([],
    what decided it)`` -- each stage it takes inputs from not copied in, and
    the finished run's state or each difference of its own deck."""
    from ..paths import FIRST_ATTEMPT, attempt_dir, attempts_in
    from ..runrecord import read_copied_from
    from .stages import inputs_of, described_points
    from ..jobset.continuation import point_done, read_points, read_run
    from ..parse.dirs.job import (COMPLETE, LIVE_STATES, completeness_of,
                                  status_words)
    from .gather import ran_otherwise
    # EVERY STAGE IT TAKES INPUTS FROM COPIED IN -- by this decision, or its
    # newest run here a copy, the run the gather takes (`job-system.md`,
    # *The task*, D5) -- said beside the rung's own differences.
    why: List[str] = []
    for upstream, filename in inputs_of(calc.task, stage):
        here = _newest(calc, upstream)
        if upstream not in copied and (here is None
                                       or read_copied_from(here) is None):
            why.append(f"{stage} takes {filename} from {upstream}, whose "
                       f"newest run here is not copied in")

    def no(said: str) -> Tuple[List[Copy], List[str]]:
        return [], why + [said]
    fbase = Path(finished.base)
    home = finished.home(stage)
    newest = _newest(finished, stage)
    if newest is None:
        return no(f"{stage}: the finished calculation holds no run of it")
    shown = _shown(fbase, newest)
    names = home.names
    points = described_points(calc.task, stage, frames=once.frames())
    theirs = rung_points_of(finished, stage)
    if points and not theirs:
        # THIS CALCULATION RUNS POINTS WHERE THE FINISHED ONE RAN ONCE: its
        # one result is a point here (frame 0, 0 V), taken over at the
        # rung's first launch (*At prep*) -- the rung itself runs here.
        return no(f"{stage}: {fbase.name} runs it once, at 0 V; this "
                  f"calculation runs it at the points "
                  f"{', '.join(p.words() for p in points)}")
    pairs: List[Tuple[object, Path]] = []
    if theirs:
        # THE FINISHED CALCULATION RAN POINTS: every result this one
        # describes held, done, in its newest run -- a rung run once here
        # takes its first frame at 0 V (`point_key`) -- and that run not
        # still going, so what is copied is what it left.
        got = read_points(finished, stage, newest, names)
        launch = got.launch
        if launch is None and got.state != "unreadable":
            return no(f"{stage}: {shown} was never launched")
        if got.state in LIVE_STATES or got.state == "unreadable":
            return no(f"{stage}: {shown} is "
                      f"{status_words(got.state, got.detail)}")
        for pt in (points or [None]):
            src = run_folder_at(theirs, newest, pt, rung=stage,
                                downstream=False)
            if src is None:
                return no(f"{stage}: {shown} holds no "
                          f"{_words(pt)} point")
            ok, said = point_done(finished, stage, newest, src, pt, names)
            if not ok:
                return no(f"{stage}: {_shown(fbase, src)} "
                          f"is short of done -- {said}")
            pairs.append((pt, src))
    else:
        _c, state, _v, detail = read_run(finished, stage, newest)
        if completeness_of(state) != COMPLETE:
            return no(f"{stage}: {shown} is {status_words(state, detail)}")
        if stage == window_rung():
            # A TRANSMISSION THAT RAN ONCE IS ITS ONE POINT, whole only with
            # what it holds -- the energies it shared among them -- as the
            # done door asks of a point (`engines/transport-reuse.md` § 8, *is
            # that point*); the deck it is compared with below renders that
            # point's energies only when it is (:func:`that_point`).
            ok, said = point_done(finished, stage, newest, newest, None, names)
            if not ok:
                return no(f"{stage}: {shown} is short of done -- {said}")
        pairs.append((None, newest))
    # THE SAME CALCULATION as the deck this calculation renders for it now,
    # at each of its results (`engines/transport.md` § 6.1).
    for pt, src in pairs:
        differs = ran_otherwise(once, stage, src, point=pt)
        if differs:
            return no(f"{stage}: {_shown(fbase, src)} "
                      f"ran another calculation -- {'; '.join(differs)}")
    if why:
        return [], why
    here = calc.home(stage)
    # WHAT THE NEWEST RUN HOLDS THAT THIS CALCULATION DOES NOT ASK, named.
    asked = {point_key(pt) for pt, _src in pairs}
    unasked = tuple(q.words() for q in theirs if point_key(q) not in asked)
    moved = _laid_here(calc, finished, stage, frames=once.frames())
    if not moved:
        # THE SAME FOLDERS: every run of it, whole, under its own name --
        # a result this calculation does not describe stays in its copy,
        # unread (*A group copied in*).
        return [_copy_of(finished, stage, attempt_dir(home.dir, n),
                         attempt_dir(here.dir, n),
                         unasked=unasked if attempt_dir(home.dir, n) == newest
                         else ())
                for n in attempts_in(home.dir)], []
    # OTHER FOLDERS -- one geometry where the finished calculation ran a
    # frame set, or a rung run once here where it ran points: the newest
    # run's results this calculation describes, re-laid as `run-0`, its
    # records naming each folder where this calculation keeps it -- its
    # own, and those of each stage it takes inputs from.
    for upstream, _filename in inputs_of(calc.task, stage):
        moved.update(_laid_here(calc, finished, upstream,
                                frames=once.frames()))
    return [_relaid_copy(finished, stage, newest,
                         attempt_dir(here.dir, FIRST_ATTEMPT),
                         tuple((src, str(pt.rel) if pt is not None else "",
                                origin(fbase, src))
                               for pt, src in pairs),
                         moved=moved, unasked=unasked)], []


def _unfinished(finished, stage: str) -> Optional[str]:
    """THE RESULTS OF THE FINISHED CALCULATION'S NEWEST RUN OF ``stage``
    THAT ARE NOT DONE, warned of (`engines/transport-reuse.md` § 7, *The
    manifest*; the user, 2026-10-25: "warning of unfinished points because this
    could indicate problems in physics or parameter choices"): each of its
    results -- a point of a rung of points, or a rung run once its one result
    -- the done door does not call done, in its words (*not finished*,
    *finished, not converged*, a file missing); ``None`` when each is done,
    when the run never launched, or while it is still going.  It decides
    nothing: a stage run once is copied when its run finished (the user,
    2026-10-25)."""
    from ..runrecord import launch_record
    from ..jobset.continuation import point_done, read_run
    newest = _newest(finished, stage)
    if newest is None:
        return None
    fbase = Path(finished.base)
    names = finished.home(stage).names
    launch = launch_record(newest)
    if launch is None:
        return None
    state = read_run(finished, stage, newest).state
    from ..parse.dirs.job import NOT_ENDED_STATES
    if state in NOT_ENDED_STATES:
        return None
    theirs = rung_points_of(finished, stage)
    missed = []
    for pt in theirs or [None]:
        folder = (RunPlace.of(newest).point(pt.rel) if pt is not None
                  else newest)
        ok, said = point_done(finished, stage, newest, folder, pt, names)
        if not ok:
            missed.append(f"{pt.words() if pt is not None else 'its result'}"
                          f" ({said})")
    if not missed:
        return None
    return (f"{_shown(fbase, newest)} holds "
            + ("a result" if len(missed) == 1 else "results")
            + f" short of done: {'; '.join(missed)} -- a result short of "
              f"done can mean a problem in the physics or in the parameter "
              f"choices")


def _laid_here(calc, finished, stage: str, *,
               frames: int) -> Dict[str, str]:
    """WHERE THIS CALCULATION KEEPS EACH RESULT of the finished one's newest
    run of ``stage`` it describes -- and that run itself -- when it keeps
    them in other folders (`engines/transport-reuse.md` § 6, *A group copied
    in*): ``{the folder in the finished calculation: its folder here}``, both
    from their calculation's folder, ``run-0`` here; empty when the folders are
    the same, every run then copied whole under its own name.  ``frames`` this
    calculation's junction holds (`gather.ReadOnce.frames`: its record's, or
    before its first prep has written one here, the junction it will take)."""
    from ..paths import FIRST_ATTEMPT, attempt_dir
    from .stages import described_points
    newest = _newest(finished, stage)
    if newest is None:
        return {}
    fbase, base = Path(finished.base), Path(calc.base)
    run = attempt_dir(calc.home(stage).dir, FIRST_ATTEMPT)
    moved = {newest: run}
    theirs = rung_points_of(finished, stage)
    for pt in described_points(calc.task, stage, frames=frames) or [None]:
        src = run_folder_at(theirs, newest, pt, rung=stage,
                            downstream=False)
        if src is not None:
            moved[src] = (RunPlace.of(run).point(pt.rel)
                          if pt is not None else run)
    if all(src.relative_to(newest) == dest.relative_to(run)
           for src, dest in moved.items()):
        return {}
    return {src.relative_to(fbase).as_posix(): dest.relative_to(base).as_posix()
            for src, dest in moved.items()}


def _relaid_copy(finished, stage: str, newest: Path, run: Path,
                 points: Tuple[Tuple[Path, str, str], ...], *,
                 moved: Dict[str, str], unasked: Tuple[str, ...]
                 ) -> Copy:
    """The newest run's results this calculation describes, as they will be
    copied re-laid (:func:`_member`): how that run ended; what is copied --
    each result's files and, for a run of points, the run's own -- its index
    and its record of what its gather gave its points -- and the engine's
    scratch left behind; and what each
    was given and continued from (`runrecord.carried_gather`, the one
    answer a launch again takes its inputs by), each run it names moved to
    where this calculation keeps it (``moved``, :func:`_laid_here`) -- a
    run copied whole keeps its name, and a result it continued from that
    this calculation does not hold is not named."""
    from ..runrecord import carried_gather, read_continued_from
    from ..warmfiles import is_scratch
    from ..jobset.continuation import read_run
    fbase = Path(finished.base)
    state = read_run(finished, stage, newest).state
    of_points = any(rel for _src, rel, _made in points)

    def here(ref) -> str:
        return moved.get(str(ref), str(ref))

    size, left, given = 0, [], []
    if of_points:
        size += sum(f.stat().st_size for f in _copied_files(newest))
        given.append((run, tuple((fn, here(src)) for src, fn
                                 in carried_gather(fbase, newest)),
                      None))
    for d in _scratch_folders(newest):
        if any(is_scratch(f.name) for f in d.iterdir()):
            left.append(f"{d.relative_to(fbase)}/")
    for src, rel, _made in points:
        carried, behind = _measured(src, named_from=fbase)
        size += carried
        left += behind
        prev = read_continued_from(src) if rel else None
        given.append((RunPlace.of(run).point(rel),
                      tuple((fn, here(r)) for r, fn
                            in carried_gather(fbase, src)),
                      moved.get(str(prev)) if prev is not None else None))
    which = ", ".join(_shown(fbase, src)
                      for src, _rel, _made in points)
    # THE RUN'S `.copied-from`: the result itself, for a rung run once here
    # (its one result is the run); else the run the results come from.
    once = len(points) == 1 and points[0][1] == ""
    # ITS LAUNCH RECORD'S RUN IT CONTINUED FROM, moved as the others are.
    was = read_continued_from(newest)
    return Copy(stage=stage, source=newest, run=run, shown=which,
                copied_from=points[0][2] if once else origin(fbase, newest),
                ended=state, size=size, left=tuple(dict.fromkeys(left)),
                points=points, given=tuple(given), unasked=unasked,
                continued_from=(moved.get(str(was)) if was is not None
                                else None))


def _scratch_folders(run: Path) -> List[Path]:
    """``run``'s scratch folders -- a device run's ``tsgf/`` -- by the role
    each says (`calcdirs.SCRATCH`)."""
    from .. import calcdirs
    out = []
    for d in sorted(run.iterdir()):
        placed = calcdirs.read(d) if d.is_dir() else None
        if placed is not None and placed.role == calcdirs.SCRATCH:
            out.append(d)
    return out


def _copy_of(finished, stage: str, source: Path, run: Path, *,
             unasked: Tuple[str, ...] = ()) -> Copy:
    """One run, as it will be copied: how it ended, what it holds -- its
    size, and the engine's scratch it leaves behind, named."""
    from ..jobset.continuation import read_run
    state = read_run(finished, stage, source).state
    size, left = _measured(source, named_from=source)
    return Copy(stage=stage, source=source, run=run,
                shown=(f"{Path(finished.base).name}/"
                       f"{source.relative_to(finished.base)}"),
                copied_from=origin(finished.base, source), ended=state,
                size=size, left=tuple(dict.fromkeys(left)), unasked=unasked)


def _measured(folder: Path, *, named_from: Path) -> Tuple[int, List[str]]:
    """WHAT THE FILES UNDER ``folder`` A COPY MAY CARRY WEIGH, in bytes --
    every file but those no copy carries (`warmfiles.never_carried`), a
    point's own records with them -- and the engine's scratch a copy leaves
    behind, each named from ``named_from``: its folder, or a file lying in
    ``named_from`` itself by its name.  The size and the scratch both
    accounts of a copy state, a run copied whole (:func:`_copy_of`) and
    each point of one copied re-laid (:func:`_relaid_copy`)."""
    from ..warmfiles import is_scratch, never_carried
    size, left = 0, []
    for f in _files(folder, carried=False):
        if is_scratch(f.name):
            where = f.parent.relative_to(named_from)
            left.append(f"{where}/" if str(where) != "." else f.name)
        elif not never_carried(f.name):
            size += f.stat().st_size
    return size, left


def _copied_files(folder: Path) -> List[Path]:
    """THE FILES OF ``folder`` ITSELF A RE-LAID COPY TAKES, in a stable order
    -- the one filter a re-laid copy (:func:`_copy_relaid`) copies by and a
    re-laid run's own files are counted by (a run copied whole takes every
    file it carries but the records its copy writes, :func:`copy_in`):
    never its sub-folders, a file no copy carries (`warmfiles.never_carried`),
    its folder's stamp, nor a record of the run's a copy writes itself or
    names runs by (`runrecord.RUN_RECORDS`, every one but those carried as
    they lie)."""
    from ..runfiles import CALCDIR_FILE
    from ..runrecord import COPY_CARRIED, RUN_RECORDS
    from ..warmfiles import never_carried
    records = {CALCDIR_FILE,
               *(r.name for r in RUN_RECORDS if r.copy != COPY_CARRIED)}
    return [f for f in sorted(folder.iterdir())
            if f.is_file() and f.name not in records
            and not never_carried(f.name)]


def _files(run: Path, *, carried: bool = True) -> List[Path]:
    """Every file under ``run`` a copy carries, in a stable order -- never
    an engine's scratch or a file the catalogue calls transient
    (`warmfiles.never_carried`, the one answer every copier asks); with
    ``carried`` false, every file there."""
    from ..warmfiles import never_carried
    out: List[Path] = []
    for here, dirs, files in os.walk(run):
        dirs.sort()
        out.extend(Path(here) / f for f in sorted(files)
                   if not (carried and never_carried(f)))
    return out


def copy_in(calc, decision: Decision, plan) -> None:
    """A group copied in, into ``plan`` (`engines/transport-reuse.md`): for
    each member, a run of it prepared here and never launched removed first;
    then every run of it copied under its own name -- its files as they are,
    the engine's scratch left behind -- its ``.copied-from``, and its launch
    record last, so a copy cut short reads as a run never launched."""
    from ..paths import attempt_dir, attempts_in
    from ..runrecord import (COPY_ANEW, COPY_LAST, RUN_RECORDS,
                             launch_record_path, write_copied_from)
    from ..jobset.materialize import empty_run
    from ..jobset.naming import stage_home, stamp_containers
    base, task = Path(calc.base), calc.task
    for stage in decision.members:
        home = stage_home(base, task, stage)
        for n in attempts_in(home.dir):
            opened = attempt_dir(home.dir, n)
            empty_run(opened, plan)
            plan.remove_folder(opened)
    for c in decision.copies:
        # THE FOLDERS ABOVE THE COPY say what they are, as those above a run
        # prep opens do (`materialize.open_run`; `project-layout.md`
        # invariant 6b) -- a member that runs once has no point folder
        # whose opening stamps its stage's.
        stamp_containers(base, c.run.parents, plan)
        record = launch_record_path(c.source)
        if c.points:
            _copy_relaid(calc, c, plan)
            continue
        # THE RUN'S OWN RECORDS a copy writes itself (`runrecord.RUN_RECORDS`:
        # its `.copied-from` anew, its launch record last), below -- at the
        # run's own top only: a point's `shared/` keeps its own.
        written = {r.path(c.source) for r in RUN_RECORDS
                   if r.copy in (COPY_LAST, COPY_ANEW)}
        for f in _files(c.source):
            if f in written:
                continue
            plan.copy(f, c.run / f.relative_to(c.source))
        write_copied_from(c.run, c.copied_from, plan=plan)
        plan.copy(record, launch_record_path(c.run))


def _copy_relaid(calc, c: Copy, plan) -> None:
    """A RE-LAID COPY into ``plan`` (`engines/transport-reuse.md` § 6, *A group
    copied in*): the run stamped as this calculation keeps it -- a run of
    points a container, a result run once here a run -- its scratch folders
    made, empty, and a run of points' own files, its index and its record of
    what its gather gave its points; each result's files where this calculation
    keeps it, its folder stamped, its own `.copied-from`; what each was given
    and continued from, each run named where this calculation keeps it
    (``c.given``); then the run's `.copied-from`, and the launch record of the
    run the results come from, last, so a copy cut short reads as a run never
    launched -- its ``continued_from`` moved as the others, or null
    (``c.continued_from``)."""
    from .. import calcdirs
    from ..runrecord import (RunRef, launch_record, write_continued_from,
                             write_copied_from, write_gathered_from,
                             write_launch_relaid)
    from ..jobset.materialize import open_scratch
    base = Path(calc.base)
    of_points = any(rel for _src, rel, _made in c.points)
    calcdirs.record(
        c.run, role=calcdirs.CONTAINER if of_points else calcdirs.RUN,
        root=base, plan=plan)
    for d in _scratch_folders(c.source):
        open_scratch(base, RunPlace.of(c.run).scratch(d.name), plan)
    if of_points:
        for f in _copied_files(c.source):
            plan.copy(f, c.run / f.name)
    for src, rel, made in c.points:
        dest = RunPlace.of(c.run).point(rel)
        if rel:
            calcdirs.record(dest, role=calcdirs.RUN, root=base, plan=plan)
        for f in _copied_files(src):
            plan.copy(f, dest / f.name)
        carry_shared(src, dest, plan, root=base)
        if rel:
            write_copied_from(dest, made, plan=plan)
    for dest, gathered, continued in c.given:
        if gathered:
            write_gathered_from(dest, [(RunRef.read(ref), fn)
                                       for fn, ref in gathered], plan=plan)
        if continued is not None:
            write_continued_from(dest, RunRef.read(continued), plan=plan)
    write_copied_from(c.run, c.copied_from, plan=plan)
    write_launch_relaid(c.run, launch_record(c.source),
                        continued_from=c.continued_from, plan=plan)


def takes_over(calc, stage: str, points, took) -> Optional[Takes]:
    """THE POINTS A RUNG OF POINTS' FIRST LAUNCH TAKES OVER from the finished
    calculation this one reuses (`engines/transport-reuse.md`) -- ``points``
    its points, ``took`` its gather as the ledger records it (each file, the
    run it came from, the point it was gathered at), each point matched by what
    that gather gives it (:func:`_takes_over`); none, said why, when that
    calculation is not there to read; ``None`` for a calculation that reuses
    nothing."""
    from .gather import ReadOnce
    if not calc.task.reuses:
        return None
    points = list(points)
    finished, gone = finished_of(calc)
    if finished is None:
        return Takes(stage, calc.task.reuses, "", (), tuple(points),
                     (gone,) if gone else ())
    base = Path(calc.base)

    def given(pt):
        # THIS LAUNCH'S OWN GATHER for the point, by the point itself (the
        # point type compares, frozen) -- one calculation's records, where
        # `point_key` matches a point across two.
        return {t["file"]: origin(base, t["from"].path(base))
                for t in took if t["point"] == pt}
    return _takes_over(calc, finished, stage, points,
                       once=ReadOnce(calc, as_prepared=True),
                       inputs=given)


def _takes_over(calc, finished, stage: str, points, *, once,
                inputs: Callable[[object], Dict[str, Optional[str]]]
                ) -> Takes:
    """THE POINTS A RUNG OF POINTS PREPARED HERE TAKES OVER at its first
    launch (`engines/transport-reuse.md` § 6, *At prep*): each of ``points``
    the finished calculation's newest run of ``stage`` holds done -- a frame
    and a voltage, matched as such; a rung it ran once, its 0 V point on frame
    0 -- that ran the same calculation as this rung's deck at that point
    (`gather.ran_otherwise`), and whose every input is the one that point was
    given: ``inputs(pt)``, each file's origin as this rung's point is given it
    (:func:`origin`; ``None`` for one computed here), against the origin of
    what the finished point gathered.  The rest are walked."""
    from .gather import ran_otherwise
    fbase = Path(finished.base)
    taken: List[Take] = []
    walked: List[object] = []
    why: List[str] = []
    run = ""
    for pt in points:
        src, newest, said = _finished_point(finished, stage, pt)
        run = run or (_shown(fbase, newest)
                      if newest is not None else "")
        if src is None:
            walked.append(pt)
            if said:
                why.append(said)
            continue
        shown = _shown(fbase, src)
        differs = ran_otherwise(once, stage, src, point=pt)
        if differs:
            walked.append(pt)
            why.append(f"{shown} ran another calculation -- "
                       f"{'; '.join(differs)}")
            continue
        if not _given_the_same(finished, newest, src, inputs(pt)):
            walked.append(pt)
            why.append(f"{pt.words()} is not given what {shown} was "
                       f"given")
            continue
        taken.append(Take(pt, src, shown, origin(fbase, src)))
    return Takes(stage, calc.task.reuses, run, tuple(taken), tuple(walked),
                 tuple(dict.fromkeys(why)))


def _given_the_same(finished, run: Path, src: Path,
                    mine: Dict[str, Optional[str]]) -> bool:
    """Whether each file this rung's point is given has the origin of what
    the finished point ``src`` of ``run`` was given -- what its
    run carries, its own record and, through the run each continued from,
    what the runs it continues from gathered (`runrecord.carried_gather`: a device
    launched warm carries the seed's density its first launch gathered),
    and the point's own record (`runrecord.read_gathered_from`)."""
    from ..runrecord import carried_gather, read_gathered_from
    fbase = Path(finished.base)
    try:
        theirs = {fn: ref for ref, fn in carried_gather(fbase, run)}
        if src != run:
            theirs.update({fn: ref for ref, fn in read_gathered_from(src)})
    except LaunchRecordError:
        return False
    return (set(mine) == set(theirs)
            and all(o is not None and o == origin(fbase, theirs[fn].path(fbase))
                    for fn, o in mine.items()))


def take_into(calc, takes: Sequence[Take], points, plan, *,
              given: Sequence[str]) -> None:
    """The points taken over, into their folders of this run, ``points``
    ``[(folder, Point)]`` (`engines/transport-reuse.md`), by the one copier
    (`materialize.take_over`): each finished point's files -- the engine's and
    the run's own account -- but the files the gather gave this point
    (``given``) and their record (`.gathered-from`), which are this run's; then
    its shared energies.  Where it came from is the run's index's
    (``taken_from``, the launch's), the one record."""
    from ..jobset.materialize import take_over
    from ..runfiles import GATHERED_FROM_FILE
    folder_of = {point_key(pt): pdir for pdir, pt in points}
    for t in takes:
        pdir = folder_of[point_key(t.point)]
        take_over(calc.base, pdir, t.source, plan,
                  leave=(*given, GATHERED_FROM_FILE))
        # ITS SHARED ENERGIES, with it (`engines/transport-reuse.md`).
        carry_shared(t.source, pdir, plan, root=calc.base)


def carry_shared(src: Path, dest: Path, plan, *, root) -> bool:
    """The ``shared/`` of the point folder ``src`` carried whole into the
    point folder ``dest``'s -- with the point taken over, warm or from the
    finished calculation, or into a run that walks the point again -- each
    folder of it stamped anew with its role where it now lies in the
    calculation at ``root``, its ``.copied-from`` last, so a copy cut short
    reads as none (`engines/transport-reuse.md`); nothing where ``src`` holds
    no ``shared/`` whole.  Whether it carried one
    (`execution/runs-of-points.md` § 2.4, *shared*)."""
    from .. import calcdirs
    from ..runfiles import CALCDIR_FILE
    from ..runrecord import copied_from_path
    from .energies import SHARED_DIR
    src, dest = Path(src) / SHARED_DIR, Path(dest) / SHARED_DIR
    record = copied_from_path(src)
    if not record.is_file():
        return False
    for f in _files(src):
        if f.name == CALCDIR_FILE:
            calcdirs.record(dest / f.parent.relative_to(src),
                            role=calcdirs.SHARED, root=root, plan=plan)
        elif f != record:
            plan.copy(f, dest / f.relative_to(src))
    plan.copy(record, copied_from_path(dest))
    return True


def shared_into(calc, pdir: Path, pt, deck: Path, held: Optional[Path],
                plan) -> None:
    """WHAT A TRANSMISSION POINT SHARES, given it at a launch that walks it
    -- a rung that runs once, its one point (``None``), the run itself
    (`engines/transport-reuse.md`): nothing where ``deck``, the one its prep
    wrote, computes its window whole; else ``held`` -- the ``shared/`` of the
    rung's newest run here at the point, when it holds them whole -- or the
    finished point the deck names: its files (:func:`_shared_files`) and its
    own ``shared/``, the folder stamped with its role, its ``.copied-from``
    last.  Refused, :class:`ValueError`, when neither is there."""
    from .. import calcdirs
    from ..runrecord import write_copied_from
    from .energies import SHARED_DIR, Contours
    contours = (Contours.of_deck(read_deck(deck)) if deck.is_file() else None)
    if contours is None:
        return
    dest = Path(pdir) / SHARED_DIR
    if held is not None and carry_shared(held, pdir, plan, root=calc.base):
        return
    from ..projects import at
    src = at(contours.source, tree_of(calc.base))
    files = _shared_files(src, calc.task.label)
    if not files:
        raise ValueError(
            f"{_words(pt)} shares energies with {contours.source}, which "
            f"holds none now, and no run of this calculation holds them -- "
            f"prepare the transmission again: it decides on what is there")
    calcdirs.record(dest, role=calcdirs.SHARED, root=calc.base, plan=plan)
    for f in files:
        plan.copy(f, dest / f.name)
    carry_shared(src, dest, plan, root=calc.base)
    # THE POINT IT IS A COPY OF, one hop -- read in the calculation that
    # point lies in, the finished one or one that one shared with.
    write_copied_from(dest, origin(calcdirs.where(src).root, src), plan=plan)


__all__ = ["Extension", "Refused", "ReuseError", "citing",
           "frame_set_of", "frame_set_refusal", "reused",
           "finished_of", "finished_junction", "write_reusing",
           "carry_pseudos", "Copy", "Take", "Takes", "Decision",
           "Reuse", "finished_window", "origin",
           "decide", "launched_contours", "that_point",
           "copy_in", "takes_over", "take_into", "carry_shared",
           "shared_into"]
