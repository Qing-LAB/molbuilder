"""``task.json`` — a calculation's description on disk, and its one reader.

Contract: ``docs/engines/stages.md`` § 6.  This module is the *only* place
that turns those bytes into objects and back, which is what makes
*"the browser writes the same bytes as the CLI"* checkable rather than
coincidental (§ 6.4).

WHAT A DESCRIPTION IS.  One calculation: which engine, which layout, what it
is a calculation *of*, which settings the user chose to tune (``varies``), and
the per-stage cells that differ (``stages[].overrides``).

**It carries only what CHANGES.**  Everything that does not is in the template
(``<label>.template.toml``), written once — so there is no ``base`` key here, and a
stage that omits a varied field renders with the template's value (§ 4).  It
**says nothing of how the calculation runs**: the queue, the run cards, the
groups, a benchmark's plan and the reports are its job request's,
``job-request.json`` (``execution/job-request.md``), and a key of that record
written here -- a description written before 2.27.0 held them -- is said, not
read: Task setup proposes the job request from it, and its Save writes it
(``job_request.before_its_own``, ``execution/job-contracts.md`` § 6.1b).

LAYER.  L1: at load it imports only stdlib-only L1 modules (``persist``,
``identity``, ``runfiles``, ``units``) and the standard library, so this
stays a leaf.
That is deliberate rather than incidental — see *the split preflight* below.
``identity`` is here because ``run.id`` is something this module DERIVES and
checks; it is the same normaliser the CLI and the browser call, which is what
§ 3 rule 1's *"it happens once"* actually requires.

THE SPLIT PREFLIGHT.  § 6.6 lists eight checks "in order, and all of it before
anything is written".  Four of them are answerable from the file alone and are
enforced here; the other four need the engine's field schema, and importing an
engine into an L1 codec is the upward import the layer rule forbids
(`architecture.md` § 3, kept by review).
Those belong to resolution (P2 below), which already has the schema in hand:

  here    the schema, read by key (:func:`family`) · ``shape`` the one layout · stage names
          of ``runfiles.STAGE_NAME_CHARS`` and unique case-insensitively · no ``overrides``
          key naming a stage field · ``overrides`` a SUBSET of ``varies`` ·
          unknown keys refused by name · ``run.id`` is what ``run.name`` and
          ``structure.formula`` derive (§ 6.1's first rule -- the check needs
          only ``identity``, which is L1 beside this one) · a transport bias
          list of numbers, starting at 0, no two points in one folder
          (``bias_token``)
  P2      the engine has a generator · every
          named field exists in the schema · every value is one that field's
          DECLARED TYPE can hold · every value of a stage's may stand for
          its item on the kind (the
          one per-value door, ``template.why_not``: refused) and is inside
          its recommended range (warned), a bias point too ·
          and § 6.6a's
          warning for two stages that RESOLVE identically, since resolving is
          P2's verb

WHY THE MESSAGES NAME THINGS.  A description is JSON sitting beside the decks,
and editing it by hand is **supported** (the plan's decision 3).
So a refusal owes a person what it owes the browser: the offending key by name,
which stage it was in, and — where the key is one edit away from a real one —
what they probably meant.
"""
from __future__ import annotations

import dataclasses as _dc
import functools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .identity import normalise_id, run_id, stage_key
from .units import volts_words
from . import persist as _persist
from .persist import (RecordRefusals, RecordUnreadable, object_of,
                      read_object, write_json)


SCHEMA = "molbuilder/task@2"
#: Its name is the catalogue's (`runfiles.WRITTEN`, `job-contracts.md` § 2.2).
from .runfiles import TASK_FILE as FILENAME  # noqa: E402
from .runfiles import JOB_REQUEST_FILE  # noqa: E402

#: § 6.7 — THE ONE LAYOUT, which every description states as its ``shape``
#: (`project-layout.md` § 1): a folder per stage, a folder per run in it --
#: the catalogue's word (`runfiles.LAYOUT`).  Every writer writes it; the
#: reader refuses any other by name.
from .runfiles import LAYOUT  # noqa: E402
from .runfiles import STAGE_NAME_CHARS  # noqa: E402

#: § 2 — "two fields, and no others".  An ``overrides`` map naming one of
#: these would be a stage redefining what a stage is.
#:
#: DERIVED FROM THE DATACLASS, not typed beside it: a hand-written tuple here
#: would be a second definition of what a `Stage` is.  Adding a field to
#: `Stage` updates this, `_check_keys`, and every caller at once.
#:
#: Defined after `Stage` (bottom of this module) because it reads its fields.

#: § 6.6 — a stage name becomes a filename, so the set is the narrow one.

STAGE_NAME_RE = re.compile(f"^[{STAGE_NAME_CHARS}]+$")


_TOP_KEYS = ("schema", _persist.WRITTEN_BY, "engine", "shape", "run",
             "structure", "varies", "stages", "calculation",
             "slots", "bias", "swap_electrodes", "reuses")


def _carries_bias(file: Mapping[str, Any]) -> bool:
    """Whether the kind ``file`` describes carries voltages (the kind
    table's ``description.carries``)."""
    from .kind_table import kind, kinds
    calc = file.get("calculation")
    return calc in kinds() and "bias" in kind(calc).description.carries


def _several_voltages(file: Mapping[str, Any]) -> bool:
    return len((file.get("bias") or {}).get("voltages_v") or ()) > 1


def _treatment_as_switch(word, file):
    """``bias.treatment``, a word before 2026-10-08, put where today's file
    states it -- ``low_bias_approximation``, yes for ``"low-bias"`` and no
    for any other -- where a list of several voltages asks it; its own key
    taken out."""
    bias = file.get("bias")
    if isinstance(bias, dict) and _several_voltages(file):
        bias.setdefault("low_bias_approximation", word == "low-bias")
    return _persist.LEFT_OUT


def _switched_off_left_out(stages, _file):
    """The stages ``enabled: false`` switched off before 2026-10-03, left
    out: they did not run."""
    return [st for st in stages
            if not (isinstance(st, dict) and st.get("enabled") is False)]


def _any_switched_off(file: Mapping[str, Any]) -> bool:
    return any(isinstance(st, dict) and st.get("enabled") is False
               for st in file.get("stages") or ())


def _retired_stage_rows() -> "tuple[_persist.KeyChange, ...]":
    """A STAGE OLDER RELEASES WROTE THAT ITS PAIR NO LONGER HOLDS beside its
    others -- each pair's in the kind table (`kind_table.Retired`), one row
    each, so reading says it: read as written, and refused at describe and
    prep by the description's check, which says where it went
    (`validation.task`, `execution/job-contracts.md` § 6.1b, *Refused at
    acting*)."""
    from .kind_table import kind, kinds, pair

    def holds(file, calculation, engine, retired) -> bool:
        names = [st.get("name") for st in file.get("stages") or ()
                 if isinstance(st, dict)]
        return (file.get("calculation") == calculation
                and _engine_of(file) == [engine]
                and retired.held_beside_others(names) is not None)
    rows = []
    for calculation in kinds():
        for engine in kind(calculation).engines:
            on = pair(calculation, engine)
            retired = on.retired if on is not None else None
            if retired is None:
                continue
            rows.append(_persist.KeyChange(
                path="stages", since=retired.since,
                when=functools.partial(holds, calculation=calculation,
                                       engine=engine, retired=retired),
                held=f"its {retired.role} a stage of its own, "
                     f"{retired.stage!r}: {retired.why}",
                read=_persist.KEPT,
                read_words="read as written; describe and prep refuse it, "
                           "its overrides set on the stages that hold it "
                           "now, on Task setup"))
    return tuple(rows)


#: WHAT A STAGE'S RUN CARD SAID OF WHAT IS COMPUTED before 2.27.0 -- moved
#: then into the stage's overrides, ``varies`` gaining them.
CARD_SCIENCE = ("restart", "density_fit")


def _card_science_into_overrides(stages, file):
    """Each run card's :data:`CARD_SCIENCE` put where today's description
    states it -- a stage's overrides, ``varies`` gaining them: a stage
    card's for its stage, the calculation's card's for every stage that
    reads it (`template.reads`) and whose own card and overrides state
    none, as a stage's card was read over the calculation's.  A value no
    stage reads stays on its card, said with it and not read; a card left
    empty is taken out; the rest of each card the job request's
    (`execution/job-contracts.md` § 6.1b)."""
    from .template import catalogue, one, reads
    engines = _engine_of(file)
    engine = engines[0] if engines else ""
    kind = str(file.get("calculation") or "")

    def read_by(name, stage):
        try:
            item = one(catalogue(), name, engine=engine or None)
        except KeyError:
            return False
        return item is not None and reads(item, engine, kind, stage)
    varies = list(file.get("varies") or ())
    whole = file.get("execution")
    every = ({k: whole[k] for k in CARD_SCIENCE if k in whole}
             if isinstance(whole, dict) else {})
    placed = set()
    for st in stages:
        if not isinstance(st, dict):
            continue
        card = st.get("execution")
        moved = ({k: card.pop(k) for k in CARD_SCIENCE if k in card}
                 if isinstance(card, dict) else {})
        if isinstance(card, dict) and not card:
            st.pop("execution")
        held = st.get("overrides") or {}
        for k, v in every.items():
            if k not in moved and k not in held and read_by(k, st.get("name")):
                moved[k] = v
                placed.add(k)
        if moved:
            st["overrides"] = {**held, **moved}
            varies += [k for k in moved if k not in varies]
    if isinstance(whole, dict):
        for k in placed:
            whole.pop(k)
        if not whole:
            file.pop("execution")
    if varies:
        file["varies"] = varies
    return stages


def _card_holds_science(file: Mapping[str, Any]) -> bool:
    cards = [st.get("execution") for st in file.get("stages") or ()
             if isinstance(st, dict)] + [file.get("execution")]
    return any(isinstance(c, dict) and any(k in c for k in CARD_SCIENCE)
               for c in cards)


def job_request_keys() -> "tuple[tuple[str, ...], tuple[str, ...]]":
    """THE KEYS OF THE JOB REQUEST A DESCRIPTION HELD before 2.27.0 -- its
    own keys and each stage's (`job_request.TOP_KEYS`, `STAGE_KEYS`) that
    are no description's: the one list the description's reader says not
    read and the job request's reads at its place then
    (`job_request.before_its_own`, `execution/job-contracts.md` § 6.1b)."""
    from .job_request import STAGE_KEYS, TOP_KEYS
    return (tuple(k for k in TOP_KEYS if k not in _TOP_KEYS),
            tuple(k for k in STAGE_KEYS if k not in STAGE_FIELDS))


def _engine_of(file: Mapping[str, Any]) -> list:
    engine = file.get("engine")
    name = engine.get("name") if isinstance(engine, dict) else None
    return [name] if name else []


#: WHY ``centre_junction`` IS READ NO MORE -- the description's key until
#: 2.6.0 and the composition record's (2.5.0) alike, said where either
#: holds it (`job-contracts.md` § 6.1b, *Said, not read*).
CENTRE_JUNCTION_RETIRED = ("a transport junction enters its calculation as "
                           "cited, its stated origin kept, since 2.6.0")


@functools.lru_cache(maxsize=1)
def family() -> "_persist.Family":
    """WHAT THE DESCRIPTION'S READER DECLARES OF ITS FILE
    (`execution/job-contracts.md` § 6.1b), read by the one door,
    `persist.by_key`: its version and its writer -- stated since 2.108.0,
    else dated by its template -- the keys it no longer holds, what an older
    description's absent or former keys meant, the template items the item
    history renamed or retired in a stage's overrides and ``varies``, and a
    stage's overrides whose meaning changed."""
    from .template import (IN_RY_BEFORE_2_101, ZERO_NOT_SET_BEFORE_2_1,
                           in_electronvolts, item_names_now, items_renamed,
                           items_retired, zero_not_set)
    moved = (f"how the calculation runs -- its allocation, run cards, "
             f"groups, bench and reports -- is its job request's "
             f"({JOB_REQUEST_FILE}) since 2.27.0: Task setup proposes the "
             f"job request from what this description held, and its Save "
             f"writes it")
    # EACH DATED by the release since which no description holds it (a
    # description's writer, else its template's, `persist.Written.before`):
    # one written since that holds it holds a key this reader does not know.
    # 2.1.0 for what went before the first release a description can be
    # dated by -- its template states its writer since then.
    moved_out = _persist.Retired(moved, since="2.27.0")
    retired = {
        "centre_junction": CENTRE_JUNCTION_RETIRED,
        "stages[].enabled": _persist.Retired(
            "a stage is in the description or not, since 2026-10-03",
            since="2.1.0"),
        **{k: moved_out for k in job_request_keys()[0]},
        **{f"stages[].{k}": moved_out for k in job_request_keys()[1]},
        **items_retired(lambda n: f"stages[].overrides.{n}", _engine_of,
                        where=f"the stage's overrides in {FILENAME}"),
    }
    rows = (
        _persist.KeyChange(
            path="calculation", since="2.1.0", absent=True,
            held="not stated -- a description left it out for an "
                 "optimization until 2026-10-06",
            read="optimization", read_words="read as an optimization"),
        _persist.KeyChange(
            path="bias", since="2.16.3", absent=True, when=_carries_bias,
            held="no voltages -- none stated for the single bias",
            read=lambda _none, _f: {"voltages_v": [0.0]},
            read_words="read as [0.0]"),
        _persist.KeyChange(
            path="bias.voltages_v", since="2.16.3", absent=True,
            when=_carries_bias,
            held="no voltages -- none stated for the single bias",
            read=lambda _none, _f: [0.0], read_words="read as [0.0]"),
        _persist.KeyChange(
            path="bias.treatment", since=None,
            held="the word for the low-bias approximation before "
                 "2026-10-08",
            read=_treatment_as_switch,
            read_words="read as low_bias_approximation: yes for "
                       "'low-bias', no for any other"),
        _persist.KeyChange(
            path="bias.low_bias_approximation", since="2.1.0", absent=True,
            when=lambda f: _several_voltages(f),
            held="not stated -- before 2026-10-08 a list of several "
                 "voltages stating no word ran the device at each",
            read=False, read_words="read as no"),
        _persist.KeyChange(
            path="stages", since="2.1.0", when=_any_switched_off,
            held="a stage switched off (enabled: false), as one could be "
                 "until 2026-10-03",
            read=_switched_off_left_out,
            read_words="left out: it did not run"),
        _persist.KeyChange(
            path="stages", since="2.27.0", when=_card_holds_science,
            held="a run card's restart and density_fit said what is "
                 "computed",
            read=_card_science_into_overrides,
            read_words="read as the overrides of the stages that read "
                       "them, varies gaining them -- one no stage reads "
                       "left on its card, not read"),
        _persist.KeyChange(
            path="varies", since=None,
            when=lambda f: (item_names_now(f.get("varies") or (),
                                           _engine_of(f))
                            != list(f.get("varies") or ())),
            held="names of settings a release renamed or retired",
            read=lambda names, f: item_names_now(names, _engine_of(f)),
            read_words="read under their names now, a retired one taken "
                       "out"),
    ) + _retired_stage_rows() + tuple(
        _persist.KeyChange(
            path=f"stages[].overrides.{name}", since="2.101.0",
            held="it was in Ry", read=in_electronvolts,
            read_words="read in eV")
        for name in IN_RY_BEFORE_2_101) + tuple(
        _persist.KeyChange(
            path=f"stages[].overrides.{name}", since="2.1.0",
            held="0 meant not set (the engine's rule)", read=zero_not_set,
            read_words="read as not set")
        for name in ZERO_NOT_SET_BEFORE_2_1)
    return _persist.Family.of(
        SCHEMA, written_by_key=_persist.WRITTEN_BY,
        written_by_since="2.108.0", dated_by="template",
        renamed=items_renamed(lambda n: f"stages[].overrides.{n}"),
        retired=retired, changes=rows)


_BIAS_KEYS = ("voltages_v", "low_bias_approximation")

#: A slot citation names its junction explicitly, by its tree-relative
#: path (`engines/transport.md` § 3.1): a finished relaxation run's folder,
#: or a structure pair's .xyz -- what makes it citable is what it holds,
#: never its name or its position in molbuilder's own layout.  FORM only
#: here: a relative path with no traversal; the tree fence and the
#: condition live where the filesystem is (`molbuilder describe` resolves, `prep` composes
#: -- transport/compose.classify_citation).
_CITATION_RE = re.compile(r"^(?!/)(?!.*\.\.)[^\s]+$")
def bias_token(v: float) -> str:
    """The ONE spelling of a bias point's directory name — ``v0``,
    ``v0.2``, ``v-0.5`` (user ruling 2026-08-29: plain v-dirs, production
    names — never the bench spelling).  Deck naming, the per-point
    attempt layout, the gather, the chain walker -- and this codec's
    refusal of two points that would share one folder -- all read this.
    Here, beside the list it spells: the codec is the lowest reader."""
    return f"v{v:g}"


#: THE THREE TREATMENTS OF A BIAS LIST, by the names every surface uses
#: (`engines/transport.md` § 2a.10; :attr:`Task.treatment`): one voltage,
#: every voltage's current from the 0 V transmission, or each voltage its own
#: self-consistent point.
SINGLE_BIAS = "single-bias"
LOW_BIAS_APPROXIMATION = "low-bias-approximation"
SELF_CONSISTENT = "self-consistent"


def token_volts(token: str) -> "float | None":
    """The voltage a bias point's directory name holds -- ``v0.2`` is 0.2 --
    the inverse of :func:`bias_token`, or ``None`` where ``token`` is not
    one."""
    if not token.startswith("v"):
        return None
    try:
        return float(token[1:])
    except ValueError:
        return None


_RUN_KEYS = ("name", "id", "created")
_STRUCTURE_KEYS = ("source", "formula", "atoms", "fingerprint")


# --------------------------------------------------------------------- #
#  The shapes                                                           #
# --------------------------------------------------------------------- #

@dataclass(frozen=True)
class Run:
    """What the user called it, and what it is called on disk.

    ``id`` is derived once and then quoted everywhere
    (``execution/run-identity.md`` § 2).  It does **not** name the
    directory — the level-③ folder is typed by the user, and this file is
    what says which calculation lives there (§ 3.0 there).

    Nor does it name the **files** (§ 2.0a, decision 26): the id is ``<label>_<formula>`` and lives here, while the label
    alone is the ``SystemLabel`` and the stem of everything on disk.  The
    label is not a field — it is :attr:`Task.label`, derived through the one
    normaliser — because storing it would be a second place for the same
    string to be wrong.  What makes deriving it safe is that ``id`` **is**
    stored and :meth:`Task.__post_init__` checks the two against each other.

    ``id`` is not defaulted.  A ``Run`` that filled it in from ``name`` would
    be a second deriver, and § 3 rule 1 is that there is one; use
    :func:`derive_run`."""
    name: str
    id: str
    created: str = ""


@dataclass(frozen=True)
class StructureRef:
    """§ 6.3 — a reference plus a witness, never a copy.

    ``source`` points into the project tree; ``formula`` and ``atoms`` record
    what was there when the description was written, and ``fingerprint`` the
    whole pair (`workingcopy_structure.StructureCodec.fingerprint`), so a
    description opened against a structure that has since changed -- an atom,
    a label, a held atom, the box -- can *say so* instead of silently
    building a different calculation under the same id.  A description
    written before the fingerprint was recorded states none, and is checked
    by ``formula`` and ``atoms`` alone."""
    source: str
    formula: str = ""
    atoms: int = 0
    fingerprint: str = ""


@dataclass(frozen=True)
class Stage:
    """§ 2 — a name and the cells that differ.  A stage is in the
    description or it is not: there is no on/off (`engines/stages.md` § 2).
    How it runs -- its run card, the job it runs in -- is the job request's
    (`execution/job-request.md` § 3.2, § 3.3)."""
    name: str
    overrides: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """THE NAME RULE, held by the object: every route to a stage --
        the reader (`_stage_from_obj`, which says this refusal as the
        file's), a producer's hand-built stages -- passes here, and a name
        becomes a filename (``<label>_<name>.fdf``) and an unquoted bash
        array literal in the runner."""
        if not isinstance(self.name, str) or not STAGE_NAME_RE.fullmatch(self.name):
            raise ValueError(
                f"stage name {self.name!r} must match [{STAGE_NAME_CHARS}]+ "
                "-- it becomes a filename and a shell word")


def label_of(name: str, *, calculation: str,
             stage_names: Sequence[str] = ()) -> str:
    """THE LABEL a calculation called ``name`` is filed under -- the
    ``SystemLabel`` / ``JOB`` literal and the stem of every file
    (`run-identity.md` § 3) -- by the one rule: the normaliser, its cap
    counting the ladder's stage token and what a rung of the kind adds
    before it, its longest lead stem
    (`kind_table.CalculationKind.label_tail`).  Asked by :attr:`Task.label`,
    and by a door that names a calculation before its description exists
    (the hand-over)."""
    from .kind_table import kind
    return normalise_id(name, stage_names=tuple(stage_names), what="name",
                        label_tail=kind(calculation).label_tail)


@dataclass(frozen=True)
class Task:
    """One calculation.

    **A Task read from disk always has both ``stages`` and ``varies``**, and
    ``stages`` always has at least one entry (§ 6.5, 2026-08-16): one stage is
    the ordinary starting point, not a special shape.

    They stay ``Optional`` on the dataclass all the same, and the asymmetry is
    deliberate rather than an oversight: the codec is the gate (:func:`of`
    refuses a description with no ``stages``, naming the fix), while the type
    still admits ``None`` so a producer can build a Task in pieces.  What the
    type must keep enforcing is that the two move TOGETHER — ``varies`` is what
    differs across the stages, so neither means anything without the other.

    ``varies`` may be empty while ``stages`` is not, and that is a different
    state rather than a loophole — several stages differing in nothing but
    their name, which § 6.6a allows (they are the honest way to say *keep
    going* when each continues from the last)."""
    engine: str
    run: Run
    #: ``None`` for exactly one calculation kind: transport, whose
    #: structure IS its junction citation (enforced in __post_init__).
    structure: Optional[StructureRef]
    #: WHICH KIND of calculation this describes -- the key into the
    #: engine's warm-file vocabulary (`job-contracts.md` § 4.2a: [base] +
    #: one section per type).  Stated by every description and every
    #: producer, never defaulted (W57 R10).
    #: Membership (does the engine have this section?) is the rules file's
    #: question, answered where the file is read -- this codec checks only
    #: the SHAPE (U0, 2026-08-13).
    calculation: str
    varies: Optional[Tuple[str, ...]] = None
    stages: Optional[Tuple[Stage, ...]] = None

    #: THE COMPOSITE'S INPUTS (engines/transport.md § 2a.14, § 3.1) -- slot name ->
    #: an EXPLICIT directory citation (a tree-relative path whose FILES
    #: satisfy the 4.1b condition; ruling Q1 + the 2026-08-29 amendment).
    #: Only a kind that cites (the kind table's ``description.cites`` -- a
    #: transport calculation's ``junction``) may carry slots, and it must
    #: carry exactly that one; its description carries NO ``structure``
    #: block, because its structure IS the citation, copied in at prep
    #: (strict composition, ruling Q2).
    #: Absent-is-a-state: empty writes no key.
    slots: Dict[str, str] = field(default_factory=dict)

    #: THE ELECTRODE RENAME IS THIS CALCULATION'S OWN (`engines/transport.md`
    #: § 4; user, 2026-10-04): ``True`` says the cited junction's
    #: ``L-electrode`` / ``R-electrode`` trade names in THIS calculation's
    #: copy of it -- compose applies it, the cited run's geometry and labels
    #: are never written, and
    #: another calculation citing the same run makes its own choice.  Only
    #: a transport description carries it; false writes no key.
    swap_electrodes: bool = False

    #: THE BIAS SWEEP AXIS, volts (engines/transport.md § 2a.10) -- like
    #: a benchmark's plan, a list of points the description asks for, not a
    #: machine's answer.  A transport description states it -- ``[0.0]``
    #: for a single bias; one stating none is refused (:meth:`__post_init__`).
    #: The first entry must be 0.0: the treatment's one zero-bias device
    #: run, or the sweep's start from equilibrium.
    bias: Tuple[float, ...] = ()
    #: THE LOW-BIAS APPROXIMATION, stated for a list of more than one
    #: voltage and only for one (`engines/transport.md` § 2a.10): ``True`` --
    #: the device and the transmission run once, at 0 V, and the record
    #: computes each voltage's current from T(E, 0); ``False`` -- every
    #: voltage gets its own device SCF and transmission, a sweep.
    low_bias_approximation: Optional[bool] = None

    #: THE FINISHED CALCULATION THIS ONE REUSES (`engines/transport.md`
    #: § 2a.16) -- its folder, tree-relative as a slot's citation is: prep
    #: copies in the groups it already computed, and a rung of points takes
    #: its converged points over at its first launch.  Only a transport
    #: description carries it; none writes no key.
    reuses: str = ""

    @property
    def treatment(self) -> Optional[str]:
        """How this description treats its bias list, by the three names
        every surface uses (`engines/transport.md` § 2a.10): `single-bias`
        for one voltage; `low-bias-approximation` or `self-consistent` for
        several, by the stated switch.  None for a kind without a bias (the
        kind table's ``description.carries``).  Stated, never inferred from
        how many points ran."""
        from .kind_table import kind as _kind
        if "bias" not in _kind(self.calculation).description.carries:
            return None
        return (SINGLE_BIAS if len(self.bias) <= 1
                else LOW_BIAS_APPROXIMATION if self.low_bias_approximation
                else SELF_CONSISTENT)

    def __post_init__(self) -> None:
        """§ 6.5 holds for the object too, not only for the file.

        Without this, ``Task(varies=(...), stages=None)`` is constructible
        and ``to_dict`` drops the ``varies`` silently -- a round-trip that
        loses intent, which is the one thing ``varies`` exists to carry
        (§ 6.2).  The two are absent together or present together, and
        ``stages`` is never an empty tuple: that would be the second
        spelling of "one stage" § 6.5 rules out."""
        check_calculation_kind(self.calculation)
        if (self.varies is None) != (self.stages is None):
            raise ValueError(
                "'varies' and 'stages' travel together "
                f"(varies={self.varies!r}, stages={self.stages!r}) -- "
                "'varies' is what differs ACROSS the stages, so neither is "
                "meaningful without the other")
        # A KIND THE KIND TABLE HOLDS, ON AN ENGINE IT RUNS ON
        # (`execution/architecture.md` § 3.3), each refused in the table's
        # sentence; and what its part on this engine fixes -- the stages,
        # every one, in order -- held by no description of it otherwise
        # (`web/task-setup.md` § 5.3).  An engine the
        # engine table does not hold is the preflight's to refuse, naming
        # the engines there are (`validation.task.preflight`, row 1).
        from .engine_table import engines as _engines
        from .kind_table import kind as _kind
        fixed = (_kind(self.calculation).on(self.engine)
                 if str(self.engine) in _engines() else None)
        if fixed is not None and fixed.stages:
            names = tuple(st.name for st in (self.stages or ()))
            if names != fixed.stages:
                raise ValueError(
                    f"{_kind(self.calculation).with_article}'s stages "
                    f"are fixed, every one, in order -- "
                    f"{', '.join(fixed.stages)} (got "
                    f"{', '.join(names) or 'none'}) -- the kind table's")
        # WHAT THE KIND'S DESCRIPTION CARRIES BEYOND EVERY KIND'S FIELDS
        # (the kind table's ``description``): a kind that cites carries that
        # one slot and no structure block -- its structure IS the citation
        # (engines/transport.md § 3.1); a field only some kinds carry is
        # refused on any other, naming those that do.
        desc = _kind(self.calculation).description
        if desc.cites:
            if set(self.slots) != {desc.cites}:
                raise ValueError(
                    f"{_kind(self.calculation).with_article} carries "
                    f"exactly one slot, {desc.cites!r} (got "
                    f"{sorted(self.slots) or 'none'}) -- what it composes "
                    f"from")
            if self.structure is not None:
                raise ValueError(
                    f"{_kind(self.calculation).with_article} carries "
                    f"no 'structure' block -- its structure IS the "
                    f"{desc.cites} citation, copied in at prep")
        else:
            if self.slots:
                raise ValueError(
                    f"'slots' belongs to a kind that cites -- "
                    f"{_carriers(None)} -- not {self.calculation!r}")
            if self.structure is None:
                raise ValueError(
                    f"'structure' is required for "
                    f"{_kind(self.calculation).with_article}; only a kind "
                    f"that cites carries none ({_carriers(None)})")
        from .kind_table import DESCRIPTION_FIELDS
        for key in DESCRIPTION_FIELDS:
            if getattr(self, key) and key not in desc.carries:
                raise ValueError(
                    f"{key!r} belongs to {_carriers(key)} alone (this "
                    f"is {self.calculation!r})")
        for name, cite in self.slots.items():
            if not isinstance(cite, str) or not _CITATION_RE.fullmatch(cite):
                raise ValueError(
                    f"slot {name!r} must cite its junction by its "
                    f"tree-relative path (no leading '/', no '..', no "
                    f"whitespace); got {cite!r}: a finished relaxation "
                    f"run's folder, or a structure pair's .xyz")
        if self.reuses and not _CITATION_RE.fullmatch(self.reuses):
            raise DescriptionError(
                f"reuses names the finished transport calculation by "
                f"its folder's tree-relative path (no leading '/', no '..', "
                f"no whitespace); got {self.reuses!r}", where="reuses")
        if "bias" in desc.carries and not self.bias:
            raise DescriptionError(
                f"{_kind(self.calculation).with_article}'s description "
                f"states its voltages -- [0.0] for a single bias",
                where="bias")
        if self.bias:
            if any(not isinstance(v, (int, float)) or isinstance(v, bool)
                   for v in self.bias):
                raise DescriptionError(
                    f"bias voltages must be numbers (got {self.bias!r})",
                    where="bias")
            if float(self.bias[0]) != 0.0:
                raise DescriptionError(
                    f"the bias list must start at 0.0 (got "
                    f"{self.bias[0]!r}) -- a list starts from equilibrium: "
                    "the low-bias approximation converges its device there, "
                    "and a sweep starts each point from the one before", where="bias")
            # TWO POINTS IN ONE FOLDER -- a repeated voltage, or two whose
            # folder names are one (`bias_token`: 0.1 and 0.1000001 are both
            # `v0.1/`) -- refused here, the one door every road reads a
            # description through (`engines/template.md` § 5.3): each point
            # is one device run in its own folder.  A point outside the
            # item's range is a recommendation's business: the description's
            # own check warns.
            folders: Dict[str, List[float]] = {}
            for v in self.bias:
                folders.setdefault(bias_token(float(v)), []).append(float(v))
            shared = [(tok, vs) for tok, vs in folders.items() if len(vs) > 1]
            if shared:
                tok, vs = shared[0]
                said = (f"repeats {volts_words(vs[0])}" if len(set(vs)) == 1 else
                        f"puts {' and '.join(repr(v) + ' V' for v in vs)} "
                        f"in one folder ({tok}/)")
                raise DescriptionError(
                    f"the bias list {said} -- each point is one device "
                    f"run in its own folder, so they would share it", where="bias")
        # THE TREATMENT, STATED where there is a choice -- a list of more
        # than one voltage -- and nowhere else (`engines/transport.md`
        # § 2a.10, TD7): never inferred from the count.
        if (len(self.bias) > 1
                and not isinstance(self.low_bias_approximation, bool)):
            raise DescriptionError(
                "Several voltages: choose yes or no under \u201cthe low-bias "
                "approximation?\u201d (--low-bias-approximation or "
                "--no-low-bias-approximation): yes, the device and the "
                "transmission run once, at 0 V; no, every voltage runs its own "
                "device SCF and transmission"
                + ("" if self.low_bias_approximation is None
                   else f"; got {self.low_bias_approximation!r}"),
                where="bias.low_bias_approximation")
        if len(self.bias) <= 1 and self.low_bias_approximation is not None:
            raise DescriptionError(
                f"bias.low_bias_approximation answers a list of "
                f"several voltages; this one has "
                f"{len(self.bias) or 'no'} point", where="bias.low_bias_approximation")
        if self.stages is not None and not self.stages:
            raise ValueError(
                "'stages' is present but empty. A job has at least one "
                "stage -- give it a single entry rather than emptying it, "
                "because an absent 'stages' is refused too: "
                '"stages": [{"name": "coarse", "overrides": {}}]')
        # The two LADDER-level refusals live here, in the codec, because
        # every route to a Task -- describe on a laptop, `task.of` on the
        # cluster, a hand-edited file -- passes through this constructor.
        if self.stages is not None:
            # CASE-INSENSITIVELY (D6): the names key filenames, and the
            # filesystems these run on include case-insensitive ones --
            # "Tight" and "tight" are one deck there.  Each repeat named as
            # written (`engines/stages.md` § 6.6).
            written: Dict[str, List[str]] = {}
            for s in self.stages:
                written.setdefault(stage_key(s.name), []).append(s.name)
            dups = [names for names in written.values() if len(names) > 1]
            if dups:
                raise ValueError(
                    "duplicate stage name(s) "
                    + "; ".join(" and ".join(map(repr, names))
                                for names in dups)
                    + " (compared case-insensitively). A stage's name keys "
                      "its directory, its deck and its status row -- two "
                      "stages sharing one silently hand one the other's "
                      "files")
        self._check_id()

    def holds(self, stage: str) -> bool:
        """Whether the description holds ``stage`` -- matched as every reader
        matches a stage's name (`identity.stage_key`).  A stage prepared and
        since removed is not held: nothing launches it or continues from it
        (`job-system.md`, *The states*)."""
        key = stage_key(stage)
        return any(stage_key(s.name) == key for s in self.stages)

    # ----- identity (run-identity.md 2, 2.0a, 3) ---------------------- #

    def _stage_names(self) -> Tuple[str, ...]:
        """The ladder, for the cap -- see :func:`~molbuilder.identity._cap_for`.

        The cap is derived from what ``<label>_<NN>_<longest stage><longest
        role>`` will occupy, so knowing the real ladder beats the fixed
        budget guessed when the stages do not exist yet.  Reading a
        description is exactly the moment they DO exist."""
        return tuple(s.name for s in self.stages) if self.stages else ()

    @property
    def label(self) -> str:
        """The ``SystemLabel`` / ``JOB`` literal, and the stem of every file.

        Derived rather than stored (see :class:`Run`), through the same
        normaliser that built half of ``run.id`` -- so the two cannot disagree
        about what the user's name normalises to, and ``__post_init__`` has
        already proved it -- by the one rule (:func:`label_of`)."""
        return label_of(self.run.name, calculation=self.calculation,
                        stage_names=self._stage_names())

    def _check_id(self) -> None:
        """``run.id`` is what ``run.name`` and ``structure.formula`` derive.

        § 3 rule 1 is *"it happens once, and the result is stored"* -- which
        only means something if somebody checks the stored value against its
        inputs.  Without this, ``id`` is a free string: a hand-edited ``name``
        (decision 3) leaves the id behind, and the
        description then says two different things about which calculation it
        is.  § 1's second failure mode is exactly that edit, and its cost is a
        run that silently starts cold.

        It refuses rather than repairing.  Which of the three fields is the
        right one is not knowable here -- a corrected formula and a renamed
        calculation look identical from inside the file -- and quietly
        rewriting the id would be the *"append a digit and carry on"* that
        § 3 rule 3 rules out, one layer up."""
        # A KIND THAT CITES: the coordinates ARE the cited attempt, so the
        # citation is the identity's second half (run-identity.md § 2's
        # rule, extended by engines/transport.md § 3.1 -- an id that
        # named no input would collide across every junction).
        from .kind_table import kind as _kind
        cites = _kind(self.calculation).description.cites
        identity = (self.slots.get(cites, "") if cites
                    else self.structure.formula)
        expected = run_id(self.run.name, identity,
                          stage_names=self._stage_names())
        if self.run.id != expected:
            raise ValueError(
                f"run.id {self.run.id!r} is not what this description "
                f"derives. run.name {self.run.name!r} + identity "
                f"{identity!r} give {expected!r}. The id is "
                f"normalised once and then quoted everywhere, so a mismatch "
                f"means one of the three was edited without the others -- and "
                f"which one is right is not something this reader may guess")

    # ----- persistence (task@2) -------------------------------------- #
    # ``to_dict`` / ``from_dict`` are the house names for a dataclass<->JSON
    # pair (26 of them under ``molbuilder/``); ``jobset/model.py::JobSet`` is
    # the closest analogue -- also a persisted plan for a multi-directory
    # unit of work, also major-checked through ``persist``.  The bodies live
    # at the foot of the module beside the refusals they use.

    def to_dict(self) -> dict:
        """This description as the JSON object § 6 specifies."""
        return _task_to_dict(self)

    @staticmethod
    def from_dict(obj: Mapping[str, Any], *,
                  given: Optional[Mapping[str, "_persist.Written"]] = None,
                  label: str = FILENAME) -> "Task":
        """Parse a description, by key (`job-contracts.md` § 6.1b) --
        ``given``, what the template saved with it states, which dates a
        description stating no writer (:func:`family`); ``label`` names it
        in what is said."""
        return _task_from_dict(obj, given=given, label=label)


# --------------------------------------------------------------------- #
#  Refusals                                                             #
# --------------------------------------------------------------------- #

#: The description reader's refusals (`persist.RecordRefusals`), each
#: calling the thing it refuses ``task.json``, the file this module owns.
_REFUSALS = RecordRefusals("task_refusal_source", FILENAME)
_SOURCE = _REFUSALS.source
_refuse = _REFUSALS.refuse
_as_object = _REFUSALS.as_object
_refuse_unknown_keys = _REFUSALS.refuse_unknown_keys


class DescriptionError(ValueError):
    """A refusal of the description's own content that NAMES WHERE in the
    file (`bias`, `bias.low_bias_approximation`), so a surface puts it
    beside the control that wrote it (`science/validation.md` § 4.1 R2)
    rather than in a status line.  A `ValueError` still: every door that
    refuses a description keeps refusing it."""

    def __init__(self, msg: str, *, where: str = "") -> None:
        super().__init__(msg)
        self.where = where


def refuse_another_layout(obj) -> None:
    """A description stating a layout other than the one, refused by name
    with its way out (`engines/stages.md` § 6.7) -- asked first of every
    description read, ``obj`` as it lies, by this module's reader.  One that
    states none is its reader's to refuse."""
    if not (isinstance(obj, Mapping) and "shape" in obj):
        return
    shape = obj["shape"]
    if shape != LAYOUT:
        _refuse(f"shape {shape!r} is not a layout molbuilder lays out: every "
                f"calculation is {LAYOUT!r} -- a folder per stage, a folder "
                f"per run in it. Describe the "
                f"calculation again, in a folder of its own.")


def check_calculation_kind(calc) -> None:
    """THE CALCULATION'S KIND IS A WORD OF THE NARROW SET -- it names a
    section of the engine's warm-file vocabulary: the one rule, asked by
    :class:`Task` and, before it looks the kind up, by the reader."""
    if not isinstance(calc, str) or not STAGE_NAME_RE.fullmatch(calc):
        raise ValueError(
            f"calculation {calc!r} must match [{STAGE_NAME_CHARS}]+ -- it "
            "names a section of the engine's warm-file vocabulary")


def _require(obj: Mapping[str, Any], key: str, *, where: str) -> Any:
    if key not in obj:
        _refuse(f"missing required key {key!r}", where=where)
    return obj[key]


# --------------------------------------------------------------------- #
#  Reading                                                              #
# --------------------------------------------------------------------- #

def _task_from_dict(obj: Mapping[str, Any], *,
                    given: Optional[Mapping[str, "_persist.Written"]] = None,
                    label: str = FILENAME) -> Task:
    """Parse a description, by key (`job-contracts.md` § 6.1b): its
    version first, then its retired keys and its rows (:func:`family`),
    each said, then its content, refusing rather than guessing."""
    if not isinstance(obj, Mapping):
        _refuse(f"expected a JSON object, got {type(obj).__name__}")
    obj = _persist.by_key(obj, family(), label=label,
                          given=given)
    _refuse_unknown_keys(obj, _TOP_KEYS, where="")

    engine_obj = _as_object(_require(obj, "engine", where=""), where="engine")
    _refuse_unknown_keys(engine_obj, ("name",), where="engine")
    engine = str(_require(engine_obj, "name", where="engine"))

    _require(obj, "shape", where="")
    refuse_another_layout(obj)

    run_obj = _as_object(_require(obj, "run", where=""), where="run")
    _refuse_unknown_keys(run_obj, _RUN_KEYS, where="run")
    run = Run(name=str(_require(run_obj, "name", where="run")),
              id=str(_require(run_obj, "id", where="run")),
              created=str(run_obj.get("created", "")))

    # the calculation TYPE first this once: whether `structure` is
    # required depends on it (transport's structure IS its citation).  Every
    # description states it -- one written before 2.1.0 that left it out,
    # read as its family's row says (:func:`family`).
    calc = _require(obj, "calculation", where="")
    try:
        check_calculation_kind(calc)
    except ValueError as exc:
        _refuse(str(exc))

    from .kind_table import kind as _kind
    cites = _kind(calc).description.cites
    if cites:
        if "structure" in obj:
            _refuse(f"{_kind(calc).with_article} carries no 'structure' "
                    f"block -- its structure IS the {cites} citation, "
                    f"copied in at prep",
                    where="structure")
        structure = None
    else:
        struct_obj = _as_object(_require(obj, "structure", where=""),
                                where="structure")
        _refuse_unknown_keys(struct_obj, _STRUCTURE_KEYS, where="structure")
        structure = StructureRef(
            source=str(_require(struct_obj, "source", where="structure")),
            formula=str(struct_obj.get("formula", "")),
            atoms=int(struct_obj.get("atoms", 0)),
            fingerprint=str(struct_obj.get("fingerprint", "")))

    # THE COMPOSITE'S KEYS (engines/transport.md § 2a.14).  Shape here;
    # the pairing rules (transport-only, junction required, bias starts
    # at 0.0) live on the dataclass so object builders meet them too.
    slots_obj = _as_object(obj.get("slots", {}), where="slots")
    slots = {}
    for name, cite in slots_obj.items():
        if not isinstance(cite, str):
            _refuse(f"slot {name!r} must be a citation string, got "
                    f"{type(cite).__name__}", where="slots")
        slots[str(name)] = cite
    bias_obj = _as_object(obj.get("bias", {}), where="bias")
    _refuse_unknown_keys(bias_obj, _BIAS_KEYS, where="bias")
    bias_raw = bias_obj.get("voltages_v", [])
    if not isinstance(bias_raw, list):
        _refuse(f"voltages_v must be a list, got "
                f"{type(bias_raw).__name__}", where="bias")
    bias = tuple(bias_raw)
    low_bias_approximation = bias_obj.get("low_bias_approximation")
    swap_electrodes = obj.get("swap_electrodes", False)
    if not isinstance(swap_electrodes, bool):
        _refuse(f"swap_electrodes is true or false, got "
                f"{type(swap_electrodes).__name__}", where="swap_electrodes")
    reuses = obj.get("reuses", "")
    if not isinstance(reuses, str):
        _refuse(f"reuses is a folder's tree-relative path, got "
                f"{type(reuses).__name__}", where="reuses")

    has_stages = "stages" in obj

    # THIS REFUSAL COMES FIRST, and that ordering is the whole point.  Until
    # 2026-08-16 a ``'varies' without 'stages'`` check sat above it and fired
    # instead on every real description -- `varies` travels with `stages`, so
    # deleting `stages` by hand always tripped the pairing check, which
    # answered with the RETIRED rule ("a description with no stages is one
    # parameter set") and never said to add a stage.  A refusal that states
    # the opposite of the contract is worse than no refusal.  The pairing
    # check is gone because this one subsumes it: `stages` is never absent,
    # so `varies` can never be the lone survivor.
    if not has_stages:
        # § 6.5 (2026-08-16): A JOB ALWAYS HAS AT LEAST ONE STAGE.  One stage
        # is the ordinary starting point, not a special shape -- it is named,
        # it gets the ordinal token, its artifacts are named like any other
        # stage's.  So there is no stage-less form to accept.
        #
        # The rule replaced one that let ``stages`` be absent, and the reason
        # is a transition nobody had specified: a stage-less run wrote
        # artifacts with NO token, and adding a second stage then left that
        # run belonging to no token at all.
        _refuse("no 'stages'. A job has at least one stage -- one is the "
                "ordinary case, not a special shape. "
                "Give it a single entry: "
                '"stages": [{"name": "coarse", "overrides": {}}]')

    raw_stages = obj["stages"]
    if not isinstance(raw_stages, (list, tuple)):
        _refuse(f"expected a list, got {type(raw_stages).__name__}",
                where="stages")

    varies = tuple(str(v) for v in obj.get("varies", ()))
    stages = tuple(_stage_from_obj(s, varies, i)
                   for i, s in enumerate(raw_stages))

    # ``varies`` stays a tuple here even when empty: it travels WITH
    # ``stages``, and an empty one is a real state -- several stages that
    # differ in nothing but their name.  (``None`` is reserved for the
    # no-stages case above, which § 6.5 spells by omitting both keys.)
    # THE LADDER'S RULES ARE THE CONSTRUCTOR'S (an empty ladder, a name two
    # stages share), said as this file's.
    try:
        return Task(engine=engine, run=run, structure=structure,
                    varies=varies, stages=stages, calculation=calc,
                    slots=slots, bias=bias,
                    low_bias_approximation=low_bias_approximation,
                    swap_electrodes=swap_electrodes, reuses=reuses)
    except DescriptionError:
        raise
    except ValueError as exc:
        _refuse(str(exc))


def _stage_from_obj(obj: Mapping[str, Any], varies: Tuple[str, ...],
                    index: int) -> Stage:
    where = f"stage {index}"
    _as_object(obj, where=where)

    name = str(obj.get("name", ""))
    where = f"stage {name!r}" if name else where
    _refuse_unknown_keys(obj, STAGE_FIELDS, where=where)
    if "name" not in obj:
        _refuse("missing required key 'name'", where=where)
    overrides = dict(_as_object(obj.get("overrides") or {},
                                where=f"{where} overrides"))
    for key in overrides:
        if key in STAGE_FIELDS:
            _refuse(f"override {key!r} names a stage field. A stage has "
                    f"exactly {', '.join(STAGE_FIELDS)}; an override may not "
                    "redefine one", where=where)

    # § 6.2 -- a SUBSET of `varies`, never a superset.
    #
    # No key outside `varies`: a demoted parameter must not leave a value
    # hiding in a stage nobody can see.  But a varied key may be ABSENT, and
    # absent means "this stage uses the TEMPLATE's value" -- a real state, and
    # the one the table draws as a quiet cell.  Requiring equality would make
    # `varies` redundant -- derivable as the key set of any stage -- and force
    # every cell to be filled with a copy.
    extra = sorted(set(overrides) - set(varies))
    if extra:
        _refuse(f"override(s) {', '.join(repr(k) for k in extra)} not listed "
                "in 'varies'. A stage may only override a field the user "
                "promoted, or a demoted parameter leaves a value hiding", where=where)

    # ITS NAME'S RULE IS THE STAGE'S own (:class:`Stage`), said as this
    # file's -- the refusal names the stage itself.
    try:
        return Stage(name=name, overrides=overrides)
    except ValueError as exc:
        _refuse(str(exc))


def varies_for(overrides_seq) -> Tuple[str, ...]:
    """The promoted columns of a ladder — every override key, first seen first.

    § 6.2: ``varies`` is *"the set of fields the user chose to tune"*, and
    ``overrides`` is a **subset** of it. A surface that supplies a ladder
    without stating ``varies`` separately has already said what varies by
    listing what each stage overrides, and asking for it twice would be a
    second place to disagree.

    **The union, and not one stage's keys**, because a stage may leave a
    promoted cell empty — that means *"use the template's value"*, which is a
    real state § 6.2 protects, not an absence of intent.
    """
    out: list = []
    for overrides in overrides_seq:
        for key in overrides or {}:
            if key not in out:
                out.append(key)
    return tuple(out)


def derive_run(name: str, formula: str = "", *, created: str = "",
               stage_names: Tuple[str, ...] = ()) -> Run:
    """Build a :class:`Run` with its id derived, not retyped.

    The one place a description's id is *made*.  § 3 rule 1 -- *"it happens
    once, when the description is written, and the result is stored"* -- is
    only true if there is one place it can happen, and a producer spelling
    ``Run(name=n, id=run_id(n, f))`` inline is a second place waiting to drift
    (the browser and the CLI must write the same bytes, § 6.4).

    ``stage_names`` is worth passing when the ladder is known: it makes the
    cap the real one rather than the budget guessed for an unknown ladder.
    :meth:`Task.__post_init__` re-derives with the stages it can see, so a
    ``Run`` built without them still checks out."""
    return Run(name=name, created=created,
               id=run_id(name, formula, stage_names=stage_names))


def path_of(base) -> Path:
    """``<base>/task.json`` -- for its writer and its door (`architecture.md`
    A16): the ground floor's join of the description's name to a folder
    (`calcdirs.description_path`)."""
    from .calcdirs import description_path
    return description_path(base)


def of(base) -> Optional[Task]:
    """THE DESCRIPTION'S DOOR (`architecture.md` § 3.2, A16): the folder's
    ``task.json`` read by key and parsed, or ``None`` when the folder holds
    none -- what the template saved with it states handed to its rows,
    which date a description stating no writer (:func:`family`,
    :func:`_saved_with`)."""
    path = path_of(base)
    if not path.is_file():
        return None
    try:
        obj = read_object(path)
    except ValueError as exc:
        raise RecordUnreadable(f"{path}: {exc}") from None
    # ITS REFUSALS AND NOTES NAME IT AS EVERY NOTE DOES (`persist.file_label`,
    # `job-contracts.md` § 6.1b, *Whose file a note is*).
    said_as = _persist.file_label(path)
    token = _SOURCE.set(said_as)
    try:
        return _from_obj(obj, said_as=said_as, given=_saved_with(Path(base)))
    finally:
        _SOURCE.reset(token)


def _saved_with(base: Path) -> Dict[str, "_persist.Written"]:
    """WHAT THE TEMPLATE SAVED WITH A DESCRIPTION STATES -- the two written
    together at describe -- through the template's door
    (`template_file.written_of`): ``{"template": Written}``, or ``{}`` where
    the folder holds no one template that reads as one."""
    from .template_file import written_of
    written = written_of(base)
    return {"template": written} if written is not None else {}


def from_text(text: str, said_as: str = FILENAME) -> Task:
    """A description that is not yet a file -- the Task setup tab's save,
    a hand-over's proposal (`task-setup.md`) -- read by the one reader;
    ``said_as`` names it in a refusal, its content's included (`_refuse`),
    as the job request's reader names its own."""
    token = _SOURCE.set(said_as)
    try:
        try:
            obj = object_of(text.encode("utf-8"))
        except ValueError as exc:
            raise RecordUnreadable(f"{said_as}: {exc}") from None
        return _from_obj(obj, said_as=said_as)
    finally:
        _SOURCE.reset(token)


def _from_obj(obj, *, said_as: str,
              given: Optional[Mapping[str, "_persist.Written"]] = None
              ) -> Task:
    refuse_another_layout(obj)
    return Task.from_dict(obj, given=given, label=said_as)


def _carriers(field: Optional[str]) -> str:
    """The kinds whose description carries ``field`` -- with ``None``, the
    kinds that cite -- as a refusal names them (the kind table's
    ``description``): *calculation='transport'*."""
    from .kind_table import carrying, kind, kinds
    names = (carrying(field) if field else
             tuple(k for k in kinds() if kind(k).description.cites))
    return " or ".join(f"calculation={k!r}" for k in names) or "no kind"


# --------------------------------------------------------------------- #
#  Writing                                                              #
# --------------------------------------------------------------------- #

def _task_to_dict(task: Task) -> dict:
    """The JSON object for a description.

    Key order is § 6's, so a written file reads like the contract's own
    example and a diff between two descriptions lines up."""
    out: dict[str, Any] = {
        "schema": SCHEMA,
        **_persist.written_by(),
        "engine": {"name": task.engine},
        "shape": LAYOUT,
        "run": {"name": task.run.name, "id": task.run.id},
    }
    if task.run.created:
        out["run"]["created"] = task.run.created
    # EVERY DESCRIPTION STATES ITS KIND.
    out["calculation"] = task.calculation
    # the composite's inputs ride where the design's example puts them
    # (engines/transport.md § 2a.14): slots, then bias, then the stages.
    if task.slots:
        out["slots"] = dict(sorted(task.slots.items()))
    if task.swap_electrodes:
        out["swap_electrodes"] = True
    if task.bias:
        out["bias"] = {"voltages_v": [float(v) for v in task.bias],
                       **({"low_bias_approximation":
                           task.low_bias_approximation}
                          if task.low_bias_approximation is not None
                          else {})}
    if task.reuses:
        out["reuses"] = task.reuses
    if task.structure is not None:
        out["structure"] = {"source": task.structure.source,
                            "formula": task.structure.formula,
                            "atoms": task.structure.atoms,
                            **({"fingerprint": task.structure.fingerprint}
                               if task.structure.fingerprint else {})}
    if task.stages:
        # Absent together, never empty -- an empty list would be a second
        # way to spell "one stage" (§ 6.5).
        out["varies"] = list(task.varies or ())
        out["stages"] = [{"name": s.name, "overrides": dict(s.overrides)}
                         for s in task.stages]
    return out


def write_task(base, task: Task, *, plan=None):
    """Write the folder's ``task.json`` atomically (``persist.write_json``)
    -- the path the owner forms (:func:`path_of`) -- or into ``plan``
    (`jobset.planned.Plan`), which writes it when it is carried out."""
    return write_json(path_of(base), task.to_dict(), plan=plan)


__all__ = ["SCHEMA", "FILENAME", "STAGE_FIELDS", "check_calculation_kind",
           "Run", "StructureRef", "Stage", "Task",
           "derive_run", "label_of", "of", "from_text", "path_of",
           "refuse_another_layout", "varies_for", "write_task"]


#: See the note beside § 2 above.  Derived here, where `Stage` is in scope.
STAGE_FIELDS: "tuple[str, ...]" = tuple(f.name for f in _dc.fields(Stage))
