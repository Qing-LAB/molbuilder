"""``resolve`` — the description and the machine become a `ParameterSet`.

**Module:** L2, **floor 3**. Reads the template (floor 2), the description
(floor 2), the ``Environment`` (floor 1), and the allocation; returns objects
and **writes nothing**. Imported by ``jobset/prep``.

**Contract:** [`execution/generator.md`](?doc=execution/generator.md) § 5 (the
object), § 4.1 (capability, this prep's ask, the sweep) and § 4.2 (a pin is the
benchmark's), § 6.1 (what floor 3 may read) ·
[`execution/script-preparation.md`](?doc=execution/script-preparation.md) § 3.0
step 2 · [`engines/stages.md`](?doc=engines/stages.md) § 4 (effective config =
the template ⊕ a stage's ``overrides``).

THE ONE IDEA THIS MODULE EXISTS FOR.  **`prep` step 2 always produces a LIST.**
A production run is that list with one element; a benchmark is the same list
with N.  Steps 3, 4 and 5 loop over it without ever asking which they are in, so
there is no ``if benchmark:`` below floor 7 — there is nothing to ask, because
the length is data.

PRECEDENCE, AND IT IS TOTAL (§ 5)::

    the template's values
      ⊕ this stage's overrides
      ⊕ the run settings         (the catalogue's default, else a run card:
                                  the stage's over the calculation's,
                                  `execution/job-request.md` § 4)
      ⊕ this sweep point's values
      ⊕ any pin
      ⊕ the rung's own answers   (`role` -- no door above may set one,
                                  `engines/template.md` § 6.4)

Every element is renderable on its own, and no downstream reader re-derives a
value.  ``provenance`` records which source set each one, which is what makes
`project-layout.md` M3's *"the numbers were wrong"* answerable rather than a
shrug.

THE ALLOCATION RIDES ON THE ELEMENT, and that is the point.  The deck writer
needs the rank count — ``BlockSize``'s ceiling is orbitals ÷ ranks — and the
wrapper writer needs the whole of it.  Both read **one object**, resolved once,
so a call site cannot forget half of it.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import (Any, Callable, List, Mapping, Optional, Sequence, Tuple,
                    Union)

from .jobset.model import AS_RESOURCE, Resources
from .template import GRID_AXIS_LETTERS, STATE_ITEMS, settings_in


class ResolveError(Exception):
    """A parameter set could not be resolved. Nothing was rendered."""


#: The allocation's own field names — everything on :class:`Resources`.
#:
#: A sweep axis naming one of these lands on the **resources**; an axis naming
#: anything else lands on the **values** (`generator.md` § 4's two families).
#: One list, so the split is a lookup rather than a judgement.
#:
#: Named for the allocation and **not** "machine axes", because the two are not
#: the same set: ``wall_slack`` rides on ``Resources`` as the exchange struct
#: to the wrapper, but it names no machine -- a run setting the cards state.
#: The split this list drives is *"where does this value go"*, which is
#: exactly the allocation's shape.
#: The riders: fields that travel ON ``Resources`` without being machine
#: axes (`execution/gpu.md` G7: ``use_gpu`` is also the bench's grid-family
#: axis, so it must reach the config that renders the deck).
#:
#: ``wall_slack`` and ``use_gpu`` land on the VALUES, and `resolve`
#: copies them onto the allocation afterwards -- which is how one value
#: legitimately reaches both the deck and the wrapper without being two facts.
#: ``notify_*`` ride ``Resources`` to reach the wrapper and name no machine;
#: they come from the JOB REQUEST's own `notify` block, so nothing resolves
#: them and nobody sweeps them.  ``max_memory_mb`` becomes no scheduler flag
#: either (`job-contracts.md` § 6.2) and is still an allocation axis: a fact
#: of the machine, which a sweep may vary.
_RIDERS: Tuple[str, ...] = tuple(
    f.name for f in dataclasses.fields(Resources)
    if f.metadata.get("axis") == "rider")

ALLOCATION_FIELDS: Tuple[str, ...] = tuple(
    f.name for f in dataclasses.fields(Resources) if f.name not in _RIDERS)

#: EVERY field ``Resources`` can hold, riders included.  A different question
#: from :data:`ALLOCATION_FIELDS` and it must not be answered with that list:
#: *"is this a machine axis?"* decides where a SWEEP AXIS lands, while *"can
#: Resources hold this?"* decides whether a TRANSLATION's answer is
#: representable.
_RESOURCE_FIELDS: Tuple[str, ...] = tuple(
    f.name for f in dataclasses.fields(Resources))


def _emitter_fields(config_cls) -> tuple:
    """Allocation fields the DECK WRITER also needs, under the config's own
    names -- **derived from the schema, never listed here.**

    Deliberately not every field of ``Resources``: a partition or a wall time
    reaches the wrapper and never the deck, and handing them to the emitter
    would invite it to render one.  The line between them is already drawn on
    the field itself, by the machine-answered flag, so this asks it.
    """
    import dataclasses
    from .template import items_of
    items = items_of(config_cls)
    return tuple(f.name for f in dataclasses.fields(config_cls)
                 if items.get(f.name) is not None and items[f.name].allocation)


@dataclass(frozen=True)
class ResolvedConfig:
    """One configuration, complete and renderable on its own (§ 5)."""

    #: The resolved engine config — what the deck writer renders.
    values: Any
    #: **This element's own allocation.** Per element, because a sweep over
    #: ``mpi_np`` gives every trial a different rank count.
    resources: Resources
    #: Which sweep coordinate this is; ``{}`` for a production run. It is what
    #: names the trial directory, so a trial needs no naming rule of its own.
    point: Mapping[str, Any] = field(default_factory=dict)
    #: The ``SystemLabel`` in force. A trial's is **relabelled**, which is what
    #: structurally stops a benchmark reading the real run's warm files.
    label: str = ""
    #: ``{field: source}`` — ``template`` · ``stage`` · ``stage_card`` ·
    #: ``calc_card`` · ``default`` · ``sweep`` · ``pin`` · ``role`` (the
    #: rung's own answer, laid on last); a launch-shape field, the fold's
    #: (``flag`` · ``run card`` · ``allocation``).
    provenance: Mapping[str, str] = field(default_factory=dict)
    #: WHO SET EACH VALUE THE RUNG'S DECK IS RENDERED FROM, as ``((item,
    #: words), ...)`` -- the deck's PROVENANCE table (`job-contracts.md`
    #: § 3.2, `engines/template.md` § 6.6 obligation 5): the kind's engine
    #: and deck items this rung reads, the scheduler's excepted, each in
    #: `template.SAID` and, for the template's, the template's own record
    #: of it (`template.SOURCE_WORDS`), an optional item nobody set with who
    #: answers it (:data:`BLANK_ANSWERED_BY`); the rows the rung decided
    #: first.  A value prep sets after it is re-worded there (:data:`SET_AFTER`).
    deck_sources: Tuple[Tuple[str, str], ...] = ()
    #: WHO SET EVERY VALUE, in the same words -- ``{field: words}`` for each
    #: field of the config, composed once with :attr:`deck_sources` (which
    #: is its deck items' rows): what the pipeline log says beside each value
    #: (`engines/template.md` § 5.4, one vocabulary).
    said: Mapping[str, str] = field(default_factory=dict)
    #: THE VALUES THE PERSON STATED -- in the template (*you set this*, or
    #: written in by hand: `template.stated_items`), a stage's override, a
    #: run card, a benchmark's row -- composed once with :attr:`said`:
    #: every field but one a layer that states nobody's value sets
    #: (:data:`NOBODYS_LAYERS`), and a template value that is a default --
    #: not chosen, or the cited run's -- or one the template does not hold.
    #: What the settings gate asks before it says a value enters nothing
    #: (`validation.validate`'s ``stated``).
    stated: frozenset = frozenset()

    @property
    def is_trial(self) -> bool:
        """Whether this element is a sweep point rather than the run itself."""
        return bool(self.point)

    def render_config(self):
        """The config **the deck writer is handed** — values ⊕ the allocation.

        § 5: *"the deck writer needs the rank count — `BlockSize`'s ceiling is
        orbitals ÷ ranks — and the wrapper writer needs the whole of it. Both
        read one object."* This is that one object, projected for the emitter.

        **Why the ask has to reach the deck at all**, when floor 2 may never
        name a machine: a deck is rendered at `prep`, for the machine that
        will run it, and it records what it assumed in its BENCH-MARKS block. A
        deck rendered without a rank count says ``mpi_np auto`` and then gets
        launched at 32 -- the ``-np 14`` / ``propor: IMAX = 0`` crash -- so
        prep renders a deck and its launch from one request, together
        (`architecture.md` A3).

        So the machine facts are **not** on the description and **are** on the
        emitter's argument. Those are different objects.
        """
        # EACH MACHINE FIELD UNDER THE CONFIG'S OWN NAME, through the one
        # map (`jobset.model.AS_RESOURCE`, `job-contracts.md` § 6.2): a run's
        # cores per rank are SIESTA's ``omp_threads`` and PySCF's
        # ``threads``, its GPU count the number in ``gres``.
        from .scheduler.quantities import parse_gres_flag
        machine = {}
        for name in _emitter_fields(type(self.values)):
            if not hasattr(self.values, name):
                continue
            field_ = AS_RESOURCE.get(name, name)
            value = getattr(self.resources, field_, None)
            if field_ == "gres" and value not in (None, ""):
                value = parse_gres_flag(value)
            if value not in (None, ""):
                machine[name] = value
        return (dataclasses.replace(self.values, **machine) if machine
                else self.values)


@dataclass(frozen=True)
class MachineTranslation:
    """The specialisation's coupling: its own axes → allocation fields.

    `project-layout.md` § 2.3.1a splits the framework from the specialisation,
    and this is the specialisation's half stated as data: **which axes are
    ours** (``axes``) and **what machine ask each point implies**
    (``to_resources``).  The benchmark's is :data:`MACHINE_AXES` with
    ``mpi_np = N, cpus_per_task = C`` and ``gres = gpu:G`` -- a count, no
    card (`scheduler.md` R2a).  ``to_resources`` receives the
    ``Environment`` as well as the point (`generator.md` § 6.1: the
    environment is one of floor 3's inputs); none of the benchmark's
    translations reads it.

    **The axes are declared, not inferred**, so the resolver can refuse an
    axis nobody owns by name: a bare callable cannot be asked what it
    consumes, and an axis silently consumed by nothing is *present but not
    honoured* — the shape this design exists to delete.
    """
    #: The axes this translation owns, in the order the grid declares them.
    axes: Tuple[str, ...]
    #: ``(point, environment) -> {allocation field: value}``.
    to_resources: Callable[[Mapping[str, Any], Any], Mapping[str, Any]]


@dataclass(frozen=True)
class ParameterSet:
    """What `prep` step 2 hands to steps 3, 4 and 5 — **always a list**.

    ``len == 1`` is a production run and ``len > 1`` a sweep, and **no reader
    below floor 7 may branch on which**: the length is the whole of the
    difference, which is what makes *kind* a value rather than a fork
    (`architecture.md` § 0's fifth axis).
    """
    elements: Tuple[ResolvedConfig, ...]
    #: Which axes produced this set, in the order they were given. Empty for a
    #: run. Kept because *"what did we vary"* is a question the summary asks and
    #: re-deriving it from the points would be guessing at intent.
    axes: Tuple[str, ...] = ()
    #: The stage this set resolves.
    stage: Optional[str] = None

    def __len__(self) -> int:
        return len(self.elements)

    def __iter__(self):
        return iter(self.elements)

    def __getitem__(self, i):
        return self.elements[i]

# --------------------------------------------------------------------- #
#  The sweep                                                            #
# --------------------------------------------------------------------- #

def _points(sweep) -> Tuple[Mapping, ...]:
    """The sweep's points, in the order the caller declared them.

    Two spellings, one meaning (`generator.md` § 4): a **mapping of axes**
    (``{axis: [values]}``) is a cross product in declaration order, and a
    **sequence of points** (``[{axis: value, ...}, ...]``) is taken verbatim —
    the form a DEPENDENT enumeration needs, where a later axis's values hang
    on an earlier axis's choice (the benchmark's cores-per-rank bracket
    depends on the ranks-per-GPU pick, so its grid is not a product).

    ``None``, ``{}`` or ``[]`` give **one empty point** rather than none —
    which is what makes a production run "the sweep of length one" instead of
    a case the caller has to remember to special-case.
    """
    if not sweep:
        return ({},)
    if isinstance(sweep, Mapping):
        import itertools
        names = list(sweep)
        combos = itertools.product(*(list(sweep[n]) for n in names))
        return tuple(dict(zip(names, c)) for c in combos)
    return tuple(dict(p) for p in sweep)


def _check_fits(asks: Mapping[str, Any], allocation: Resources) -> None:
    """§ 4.1: *the sweep fits inside this prep's ask* -- a point past it is
    refused.

    ``asks`` is the point's machine half AFTER any translation, so a derived
    rank count is bounded exactly like one the sweep named directly — its keys
    are allocation fields by construction.

    **Not clamped, and not checked against capability instead.** Clamping would
    silently measure something other than what was asked for, and capability is
    the wrong bound: what you may use in this job is what you *asked* for, and
    asking for less is often the better choice (the priority trade).
    """
    for axis, value in asks.items():
        ceiling = getattr(allocation, axis, None)
        if axis == "gres":
            # A GPU COUNT bounds a trial as a rank count does (§ 4.1: this
            # prep's ask holds ranks, cores per rank and GPUs), each read as
            # the count it spells (`quantities.parse_gres_flag`).
            from .scheduler.quantities import parse_gres_flag
            value, ceiling = (None if v in (None, "") else parse_gres_flag(v)
                              for v in (value, ceiling))
        if ceiling is None or not isinstance(value, int) \
                or not isinstance(ceiling, int):
            continue
        if value > ceiling:
            said = "GPUs" if axis == "gres" else axis
            from .jobset.placement import LAUNCH_FIELDS
            raise ResolveError(
                f"this sweep asks for {said}={value}, which exceeds this "
                f"prep's ask of {said}={ceiling}.\n"
                f"  A sweep is bounded by what you ASKED FOR, not by what the "
                f"machine has -- asking for less is often the better choice, "
                f"because how a job is scheduled depends on how much you ask "
                f"for.\n"
                f"  Either raise this prep's ask ("
                + ", ".join(LAUNCH_FIELDS[f].flag for f in
                            ("mpi_np", "cpus_per_task", "gres"))
                + "), or drop the point. It is refused rather than "
                "clamped, because a clamped trial measures something you "
                "did not ask for.")


# --------------------------------------------------------------------- #
#  The resolver                                                         #
# --------------------------------------------------------------------- #

def _refuse_a_stated_answer(parsed, engine: str, kind: str) -> None:
    """A template value on an item the rung fixes is refused unless it IS
    the item's one answer wherever it is read (`engines/template.md` § 6.4,
    `template.fixed_answers`).

    The template writer leaves such an item valueless; a value that states
    that one answer is read as it -- that answer written into the file by
    hand, SIESTA's per-step forces and coordinates, say.  An item
    answered rung by rung -- the device's solver -- or point by point -- the
    bias -- has no one answer a calculation-wide file could state, so any
    value there is refused; so is any other value, which the answer would be
    laid over without a word.  ``parsed`` is the template as
    `template.read_template` read it.
    """
    from .template import fixed_answers, fixed_by_role, select, why_role
    fixed = fixed_by_role(engine, kind)
    alike = fixed_answers(engine, kind)
    mine = select(parsed, engine=engine) if parsed.engines else parsed.items
    for it in mine:
        if not it.is_set or it.name not in fixed:
            continue
        if it.name in alike and it.value == alike[it.name]:
            continue
        at = f" at {alike[it.name]!r}" if it.name in alike else ""
        raise ResolveError(
            f"the template sets {it.name!r} to {it.value!r}, which the "
            f"stage fixes{at}: {why_role(it.name)}.  Remove the value from "
            f"the template.")


#: WHO SETS A VALUE AFTER THE LAYERS -- the deck's PROVENANCE table's words
#: for the deck's ``SystemLabel`` where prep spells it (`job-contracts.md`
#: § 3.2): a transport rung's from the calculation's label
#: (`jobset/prep.py`, C2), a bench trial's with its coordinate
#: (`job-contracts.md` § 6.3).
SET_AFTER = {
    "rung_label": "the stage's label -- spelt from the calculation's",
    "trial_label": "this trial -- the calculation's label with its coordinate",
}

#: WHO ANSWERS AN OPTIONAL ITEM NOBODY SET -- the table's words after *not
#: chosen*, where they are not the item's own: the electronic state's (ES1,
#: `science/chemistry-correctness.md` § 2a; the deck's own note says from
#: what), its form's *(auto)* standing in the electronic-state card that
#: says what decides it.  Every other says what its blank means in the
#: catalogue's words for it, the form's (`null_label`: *no lower end*,
#: *worked out from the k-point grid and the solver*), which every optional
#: item states (`engines/template.md` § 5).
BLANK_ANSWERED_BY = {
    name: "the electronic state decides it" for name in STATE_ITEMS}


def _blank_words(item) -> Optional[str]:
    """What an optional ``item``'s blank means, as the deck's table says it
    (:data:`BLANK_ANSWERED_BY`) -- ``None`` for an item that is not
    optional, or no item."""
    if item is None or not item.optional:
        return None
    return (BLANK_ANSWERED_BY.get(item.name)
            or item.null_label.strip().strip("()"))


def _deck_items(engine: str, kind: str, stage: str) -> Mapping[str, bool]:
    """The items a rung's deck is rendered from, each with whether it is
    optional -- the kind's engine and deck items the rung reads
    (`template.reads`), the scheduler's excepted: their values are the
    run's, which the run script's ``resolved-defaults`` reports."""
    from .template import catalogue, reads, select
    return {it.name: it.optional
            for it in select(catalogue(), engine=engine,
                             kind=("engine", "deck"), calculation=kind)
            if not it.allocation and reads(it, engine, kind, stage)}


def _deck_sources(values, provenance: Mapping[str, str],
                  origins: Mapping[str, Optional[str]],
                  items: Mapping[str, Optional[str]]
                  ) -> Tuple[Tuple[str, str], ...]:
    """``((item, who), ...)`` for :attr:`ResolvedConfig.deck_sources`, in
    the pipeline log's order (`pipeline_log.config_rows`: what the rung
    decided first).  A template value says whose it is as the template
    records it -- *not recorded* for a file written before the record -- and
    an optional item nobody set says what its blank means (``items``, each
    name's :func:`_blank_words`)."""
    from .pipeline_log import config_rows
    from .template import SAID, SOURCE_WORDS
    rows = []
    for name, value, src in config_rows(values, provenance):
        if name not in items:
            continue
        who = SAID[src]
        if src == "template":
            who = f"{who} · {SOURCE_WORDS[origins.get(name) or 'unrecorded']}"
        if src == "default" and value is None:
            # A RUN SETTING WITH NO DEFAULT, stated by no card: its not-set
            # line's answer (`job-request.md` § 4).
            who = SOURCE_WORDS["default"]
        if value is None and items[name] is not None:
            who = f"{who} · {items[name]}"
        rows.append((name, who))
    return tuple(rows)


#: THE LAYERS THAT STATE NOBODY'S VALUE (`template.SAID`): the catalogue's
#: default and the rung's own answer.  A pin is a benchmark's -- its row's
#: one point, or what every trial fixes -- and stated, as a sweep point is.
NOBODYS_LAYERS = frozenset({"default", "role"})


def _stated(provenance: Mapping[str, str], in_template) -> frozenset:
    """The fields whose value the person stated (:attr:`ResolvedConfig.
    stated`): set by a layer that states someone's value, or by the
    template where its record says the person stated it (``in_template``,
    `template.stated_items`)."""
    return frozenset(
        name for name, src in provenance.items()
        if src not in NOBODYS_LAYERS
        and (src != "template" or name in in_template))


def said_by(sources, name: str, who: str) -> Tuple[Tuple[str, str], ...]:
    """``sources`` with ``name``'s row saying ``who`` -- for a value a step
    after ``resolve`` sets (:data:`SET_AFTER`), so the deck's table names
    the step that set what the deck writes."""
    return tuple((n, who if n == name else w) for n, w in sources)


def _refuse_what_cannot_stand(values, provenance: Mapping[str, str],
                              engine: str, kind: str) -> None:
    """A resolved value that cannot stand for its item on this kind is
    refused, naming where it came from and the ONE reason the per-value door
    gives (`engines/template.md` § 5.3, ``template.why_not``): a component
    the kind fixes -- a transport calculation's third k component -- a
    choice the kind does not offer -- a vibration's relaxation set to
    ``none`` -- or a value at or below its hard limit -- ``fc_displacement
    = 0``.  One pass and one door, so one value draws one refusal."""
    from .template import SAID, catalogue, select, shown, why_not
    for it in select(catalogue(), engine=engine, calculation=kind):
        have = getattr(values, it.name, None)
        clause = why_not(it, have, engine=engine, kind=kind)
        if clause:
            src = provenance.get(it.name, "template")
            raise ResolveError(
                f"{SAID[src]} sets {it.name} = {shown(have)}{clause}.")


def resolve(template_text: str, task, *,
            allocation: Resources,
            stage: Optional[str] = None,
            sweep: Union[Mapping[str, Sequence[Any]],
                         Sequence[Mapping[str, Any]], None] = None,
            pins: Optional[Mapping[str, Any]] = None,
            run_settings: Optional[Mapping[str, Tuple[Any, str]]] = None,
            launch_from: Optional[Mapping[str, str]] = None,
            translation: Optional[MachineTranslation] = None,
            environment: Any = None) -> ParameterSet:
    """Turn the description and this machine's allocation into a `ParameterSet`.

    ``template_text`` is the calculation's ``<label>.template.toml``; ``task``
    its parsed description, whose engine's record names the config class it
    rebuilds into (`engine_table.config_class`).
    ``stage`` names which rung of the ladder to resolve — required when the
    description has one, refused when it does not.

    ``sweep`` is ``{axis: [values]}`` (a cross product) or an explicit
    ``[{axis: value, ...}, ...]`` (a dependent enumeration — see
    :func:`_points`), and turns the result into a list of that many points;
    ``run_settings`` are the run settings the job request's cards state,
    ``{name: (value, "stage_card" | "calc_card")}`` -- laid over the
    template, which holds none of them, under the sweep; a run setting no
    card states is the catalogue's default, not chosen, laid here
    (`template.default_of`; `execution/job-request.md` § 4).
    ``launch_from`` says where each field of ``allocation`` was stated,
    ``{Resources field: "flag" | "run card" | "bench card" | "allocation"}``
    (`jobset/prep_inputs.fold_allocation`), so the launch shape is said by
    its source; a field it does not name is the allocation's.  ``pins`` are
    a benchmark trial's alone: its one-point declarations and its
    measurement pins (`generator.md` § 4.2), laid last but the rung's
    answers.

    ``translation`` is the specialisation's coupling
    (:class:`MachineTranslation`): its declared axes, and what machine ask
    each point implies.  It is an input to the ONE builder rather than a
    second builder: an axis that names neither a schema field, an allocation
    field, nor a declared translation axis is refused by name, and what the
    translation returns is bounded by the allocation exactly like a
    directly-named machine axis (§ 4.1).  ``environment`` is floor 1's answer
    (`generator.md` § 6.1) and is handed to the translation, which is where a
    machine fact like the GPU type is legitimately read.

    Raises :class:`ResolveError` when the stage does not exist, when a sweep
    point exceeds this prep's ask, when an axis names nothing, or when a pin
    names something the schema does not have.
    """
    from .engine_table import config_class
    from .template import config_from_template, read_template, stated_items
    config_cls = config_class(str(task.engine))

    # THE TEMPLATE'S OWN REFUSALS ARE RESOLVE'S -- an item the schema does
    # not know, a value that is not one of today's choices.  They arrive as
    # ValueError, translated here, once, so this function raises what its
    # docstring says it raises.  The file is read once, for the values, the
    # stated answers and whose each value is.
    try:
        _parsed = read_template(template_text)
        base = config_from_template(_parsed, config_cls)
    except ValueError as exc:
        raise ResolveError(str(exc)) from exc
    provenance = {f.name: "template" for f in dataclasses.fields(config_cls)}

    # § 7's membership rule, spelled ONCE (template.template_fields): a
    # field tagged as the allocation's is a machine fact floor 2 must
    # never carry, so overrides, pins and parameter axes are all gated on
    # the TEMPLATE-ELIGIBLE set.
    from .template import template_fields
    known = template_fields(config_cls)
    machine_facts = ({f.name for f in dataclasses.fields(config_cls)}
                     - known)

    stage_obj = _stage_of(task, stage)

    # THE RUNG'S OWN ANSWERS -- the catalogue's `role` (`template.md` § 6.4):
    # values nobody chooses, because the rung that runs them fixes them (a
    # transport rung's solver, SIESTA's per-step forces and coordinates).
    # Asked ONCE: every door below that could set one refuses, and the
    # answers are laid on each element last, so the gate, the record and
    # the deck read one value.
    from .template import (accepts, fixed_by_role, items_of,
                           role_answers, shown, why_role)
    _engine = task.engine
    _kind = task.calculation
    _items = items_of(engine=_engine)
    fixed = fixed_by_role(_engine, _kind)
    answers = role_answers(_engine, _kind, stage_obj.name)
    _refuse_a_stated_answer(_parsed, _engine, _kind)

    # WHOSE EACH TEMPLATE VALUE IS, as the file records it, and the items
    # this rung's deck is rendered from: the deck's PROVENANCE table says,
    # per value, who set it (`job-contracts.md` § 3.2).
    origins = {it.name: it.source for it in _parsed.items}
    in_template = stated_items(_parsed)
    deck_items = _deck_items(_engine, _kind, stage_obj.name)
    # WHO SET EACH VALUE is said of what this kind carries: an item of
    # another kind (a transport rung's electrode on an optimization) is no
    # value of this calculation's.
    every_item = {f.name: _blank_words(_items.get(f.name))
                  for f in dataclasses.fields(config_cls)
                  if _items.get(f.name) is None
                  or _items[f.name].carried_by(_kind)}

    if stage_obj.overrides:
        # EVERY OVERRIDE MAY STAND ON ITS RUNG -- the setting door, asked in
        # a stage's overrides (`engines/template.md` § 5.4): not a run
        # setting (the job request's, `execution/job-request.md` § 2), not
        # one every stage shares (the electronic state, transport's shared
        # rows), not one the rung fixes (T-F5: a device override of the bias
        # ran the device at one voltage and the transmission at another),
        # not one this rung does not read (plan § 5w K4); its type, the
        # kind's choices, its limits.  Refused HERE, the one door every
        # kind's prep goes through; a name no field carries is
        # `effective_config`'s.
        for key in sorted(stage_obj.overrides):
            it = _items.get(key)
            value = stage_obj.overrides[key]
            clause = (accepts(it, value, "override", engine=_engine,
                              kind=_kind, stage=stage_obj.name)
                      if it is not None else None)
            if clause:
                raise ResolveError(f"stage {stage_obj.name!r} sets {key} = "
                                   f"{shown(value)}{clause}.")
        try:
            base = _overridden(base, stage_obj, engine=_engine, kind=_kind)
        except ValueError as exc:
            # An override naming no field, or a value outside its declared
            # range -- a person's edit, said by name (the same translation).
            raise ResolveError(str(exc)) from exc
        provenance.update({k: "stage" for k in stage_obj.overrides})

    # THE RUN SETTINGS (`execution/job-request.md` § 4): the template holds
    # none, so each is the catalogue's default -- not chosen, the ONE
    # default (`template.default_of`), laid over whatever the config class
    # held -- until a run card states it, the stage's over the
    # calculation's: the values prep's card read took through the setting
    # door (:func:`card_settings`, `engines/template.md` § 5.4).
    from .template import default_of, is_run_setting
    ours = {k for k in known if _items.get(k) is not None
            and is_run_setting(_items[k])}
    run_settings = dict(run_settings or {})
    try:
        base = effective_config(base, {
            **{k: default_of(_items[k], _kind) for k in ours
               if k not in run_settings},
            **{k: v for k, (v, _layer) in run_settings.items()}})
    except ValueError as exc:
        raise ResolveError(str(exc)) from exc
    provenance.update({k: "default" for k in ours})
    provenance.update({k: layer for k, (_v, layer)
                       in run_settings.items()})

    pins = dict(pins or {})
    bad = sorted(set(pins) & machine_facts)
    if bad:
        raise ResolveError(
            f"pin(s) {', '.join(map(repr, bad))} name machine fact(s)"
            f". A pin overrides a template item "
            f"for this prep only; the machine's asks travel as the "
            f"allocation, never as items.")
    # A PIN is a benchmark row's one point: a key nothing holds, in the one
    # sentence for unknown keys -- never a retired setting's story
    # (`engines/template.md` § 3).
    from .persist import unknown_keys
    # ...its near one among what a pin may name: a setting a benchmark row
    # sweeps, never a machine fact or what the stage fixes, which the checks
    # either side of this refuse.
    said = unknown_keys([k for k in pins if k not in known],
                        [s for s in settings_in("bench", engine=_engine,
                                                kind=_kind)
                         if s not in machine_facts and s not in fixed],
                        list_known=False,
                        note=(f".  A pin overrides a template item of the "
                              f"{config_cls.__name__} schema for this prep "
                              f"only; it cannot invent one"))
    if said:
        raise ResolveError(f"pins: {said}.")
    held = sorted(set(pins) & fixed)
    if held:
        raise ResolveError(
            f"pin(s) {', '.join(map(repr, held))} name what the stage fixes: "
            f"{why_role(held[0])}.")

    elements: List[ResolvedConfig] = []
    points = _points(sweep)
    held = sorted({k for p in points for k in p} & fixed)
    if held:
        raise ResolveError(
            f"sweep axis(es) {', '.join(map(repr, held))} name what the stage "
            f"fixes: {why_role(held[0])}.")
    for point in points:
        prov = dict(provenance)

        # A point's axes split by WHERE they land, and the split is a lookup
        # rather than a judgement: a name on Resources is a machine axis, a
        # name in the schema is a parameter axis (generator.md § 4), and a
        # name on the translation's declared axes is the specialisation's own
        # coordinate.  An axis on none of the three lists names nothing, and
        # is refused BY NAME — with or without a translation, because an axis
        # silently consumed by nothing would be present but not honoured.
        machine = {k: v for k, v in point.items() if k in ALLOCATION_FIELDS}
        params = {k: v for k, v in point.items()
                  if k not in ALLOCATION_FIELDS and k in known}
        owned = set(translation.axes) if translation is not None else set()
        orphans = sorted(set(point) - set(machine) - set(params) - owned)
        if orphans:
            hint = ""
            mistagged = sorted(set(orphans) & machine_facts)
            if mistagged:
                # e.g. ``omp_threads``: a config field whose EXCHANGE name
                # is the allocation's (cpus_per_task) -- § 7 again, with
                # the road named instead of the bare refusal.
                hint = (f"  ({', '.join(map(repr, mistagged))} is a "
                        f"machine fact -- sweep an allocation axis "
                        f"({', '.join(sorted(ALLOCATION_FIELDS))}) or a "
                        f"declared translation axis instead.)")
            raise ResolveError(
                f"sweep axis(es) {', '.join(repr(k) for k in orphans)} name "
                f"neither a template item of {config_cls.__name__}, an "
                f"allocation field, "
                f"nor a declared translation axis"
                f"{' (' + ', '.join(sorted(owned)) + ')' if owned else ''}. "
                f"An axis is a parameter, a machine ask, or the "
                f"specialisation's own coordinate." + hint)
        ours = [a for a in (translation.axes if translation else ()) if a in point]
        if ours:
            missing = [a for a in translation.axes if a not in point]
            if missing:
                raise ResolveError(
                    f"point {dict(point)!r} carries translation axis(es) "
                    f"{', '.join(repr(a) for a in ours)} but not "
                    f"{', '.join(repr(a) for a in missing)}. A translation's "
                    f"axes travel together; a partial coordinate would make "
                    f"the machine ask a guess.")
            delta = dict(translation.to_resources(point, environment))
            bad = sorted(set(delta) - set(_RESOURCE_FIELDS))
            if bad:
                raise ResolveError(
                    f"the translation returned "
                    f"{', '.join(repr(k) for k in bad)}, which name nothing "
                    f"on Resources. A translation may only answer with "
                    f"fields the allocation can hold "
                    f"({', '.join(sorted(_RESOURCE_FIELDS))}).")
            machine.update(delta)
        # The bound applies to what the point ASKS FOR, translated or not --
        # a trial whose derived rank count exceeds this prep's ask is the same
        # refusal as one that named mpi_np directly (§ 4.1).
        _check_fits(machine, allocation)

        values = base
        if params:
            values = effective_config(values, params)
            prov.update({k: "sweep" for k in params})
        if pins:
            values = effective_config(values, pins)
            prov.update({k: "pin" for k in pins})
        # THE RUNG'S ANSWERS, LAST -- every door above that could set one
        # has refused, so this layer replaces nothing a person said.
        if answers:
            values = effective_config(values, answers)
            prov.update({k: "role" for k in answers})
        # ...AND NOTHING THAT CANNOT STAND FOR ITS ITEM ON THIS KIND -- a
        # component the kind fixes, a choice it does not offer, a value past
        # a hard limit (`template.md` § 5.3) -- whatever layer set it.
        _refuse_what_cannot_stand(values, prov, _engine, _kind)

        resources = dataclasses.replace(allocation, **machine)
        # THE LAUNCH SHAPE, SAID BY WHERE IT WAS STATED (`engines/
        # template.md` § 5.4): a trial's point, else the fold's source, else
        # nobody -- never the template, which carries none.
        for name in _emitter_fields(config_cls):
            field_ = AS_RESOURCE.get(name, name)
            prov[name] = (
                "sweep" if field_ in machine
                else (launch_from or {}).get(field_, "allocation")
                if getattr(resources, field_, None) not in (None, "")
                else "default")
        # § 6.2's translation boundary (job-contracts.md): floor 3 maps
        # config → exchange HERE.  THE WALL SLACK (`running-a-job.md` § 3.6),
        # the rider a run card states: an explicitly stated allocation
        # wins; otherwise the run card's value, else the catalogue's
        # default, rides the element for its wrapper.
        if resources.wall_slack is None:
            slack = getattr(values, "wall_slack", None)
            if slack is not None:
                resources = dataclasses.replace(resources,
                                                wall_slack=int(slack))

        # ``use_gpu`` RIDES THE SAME WAY (`execution/gpu.md` G7), ALWAYS
        # the values' answer, never an allocation's: it is what
        # the deck renders, and the job's GPU request is read off it
        # (`jobset.model.gpu_request`) -- an allocation stating its own would
        # be a second answer, and nothing states one.  A RUNG THAT DOES NOT
        # READ IT runs no GPU, whatever the template says (`stages.md`
        # § 6.8d): a transport ladder's transmission.
        wants_gpu = (getattr(values, "use_gpu", None)
                     if "use_gpu" in deck_items else False)
        if wants_gpu is not None:
            resources = dataclasses.replace(resources,
                                            use_gpu=bool(wants_gpu))
        # A BENCHMARK'S GPU COUNT IS ITS CEILING (§ 4.1: this prep's ask
        # bounds the sweep, `_check_fits`), never a trial's ask: a trial on
        # the CPU asks no GPU, whatever the prep was allowed (`gpu.md` G5).
        if point and not resources.use_gpu and resources.gres:
            resources = dataclasses.replace(resources, gres=None)

        element = ResolvedConfig(
            values=values,
            resources=resources,
            point=dict(point),
            label=_label_for(task.label, point, stage, engine=task.engine),
            provenance=prov,
        )
        # WHO SET EACH VALUE, composed ONCE for every field, on the values
        # the deck is handed (the launch shape folded in); the deck's table
        # is its own items' rows.
        said = _deck_sources(element.render_config(), prov, origins,
                             every_item)
        elements.append(dataclasses.replace(
            element,
            deck_sources=tuple((n, w) for n, w in said if n in deck_items),
            said=dict(said), stated=_stated(prov, in_template)))

    # Two points may render ONE label -- the token drops out-of-set
    # characters (`job-contracts.md` § 6.3), so "ELPA-1" and "ELPA1" would
    # collide -- and a shared label is a shared trial directory and a shared
    # ``SystemLabel``: the second point overwrites the first's warm files
    # and results.  Refused by point, not deduped: both were declared.
    _seen: dict = {}
    for el in elements:
        if el.label in _seen:
            raise ResolveError(
                f"two sweep points render the same label {el.label!r}: "
                f"{dict(_seen[el.label])!r} and {dict(el.point)!r}.  The "
                f"coordinate token stays inside [A-Za-z0-9_] by dropping "
                f"other characters, so distinct "
                f"values can collide -- drop one point or re-spell a "
                f"declared value.")
        _seen[el.label] = el.point
    return ParameterSet(elements=tuple(elements),
                        axes=_axes_of(sweep, points),
                        stage=stage_obj.name)


def _overridden(base, stage_obj, *, engine: str, kind: str):
    """THE STAGE'S LAYER, the one composition of it: ``base`` -- the
    template's values -- with ``stage_obj``'s overrides laid on it, each
    name among what a stage may override on its rung
    (`template.settings_in`, ``"override"``).  :func:`resolve` lays it once
    its refusals of an override have passed, then its run settings, a
    point and its pins; :func:`resolved_ladder` lays it alone; both lay the
    rung's own answers last.  An override naming no field, or a value past
    its declared range, is ``ValueError`` (`effective_config`)."""
    if not stage_obj.overrides:
        return base
    return effective_config(
        base, stage_obj.overrides,
        among=settings_in("override", engine=engine, kind=kind,
                          stage=stage_obj.name))


def resolved_ladder(template_text: str, task) -> List[Tuple[str, Any]]:
    """``[(stage name, resolved config)]`` for every stage of the ladder, in
    ladder order — the sequence checks' input (`engines/stages.md` § 6.4 /
    § 6.6a), resolved by the SAME primitives as `prep task` step 2 (template
    ⊕ stage overrides ⊕ the rung's own answers), so what the checks compare
    is what the decks compute -- a rung's ``restart`` included, which § 6.6a
    reads.  No run setting is laid in: the job request says how a rung runs,
    never what it computes (`execution/job-request.md` § 1, A17).

    Exists so the surface that surfaces those findings does not re-derive
    the resolution with primitives of its own — a surface collects and
    renders, and composes nothing (`architecture.md` A12).
    """
    from .engine_table import config_class
    from .template import config_from_template, role_answers
    base = config_from_template(template_text, config_class(str(task.engine)))
    engine = task.engine
    kind = task.calculation
    out: List[Tuple[str, Any]] = []
    for s in (task.stages or ()):
        values = _overridden(base, s, engine=engine, kind=kind)
        # ...and the rung's own answers, last, as `resolve` lays them.
        answers = role_answers(engine, kind, s.name)
        out.append((s.name,
                    effective_config(values, answers) if answers else values))
    return out


def _axes_of(sweep, points: Tuple[Mapping, ...]) -> Tuple[str, ...]:
    """Which axes produced this set, in the order they were given.

    The mapping form declares them directly; the explicit-points form carries
    them in each point, so the first point's keys speak for the set (every
    point of one enumeration answers the same question).
    """
    if not sweep:
        return ()
    if isinstance(sweep, Mapping):
        return tuple(sweep)
    return tuple(points[0]) if points and points[0] else ()


def _stage_of(task, stage: Optional[str]):
    """The rung this prep is for, refusing rather than picking one.

    Never picks the lone stage of a one-rung ladder either:
    `engines/stages.md` § 6.5 makes one
    stage an ordinary stage, so it is named like any other and guessing it
    would be the implicit rule that rule exists to delete.
    """
    if not stage:
        raise ResolveError(
            f"this description has a ladder, so a stage has to be named. "
            f"Available: {', '.join(s.name for s in task.stages)}.")
    for s in task.stages:
        if s.name == stage:
            return s
    raise ResolveError(
        f"no stage named {stage!r} in this description. Available: "
        f"{', '.join(s.name for s in task.stages)}.")


def effective_config(template, overrides: Mapping[str, Any], *,
                     where: str = "", among=None):
    """Resolve one stage against the backbone: **the one place this happens.**

    ``engines/stages.md`` § 4::

        effective config = the template's values ⊕ that stage's ``overrides``

    ``template`` is the science backbone — every field, with the value the
    user set or the default they did not touch.  ``overrides`` is the mapping
    of cells that differ.

    ``where`` names whoever supplied the overrides — a stage's name, usually.
    It is used **only** in the refusal, because *"stage 'tight' overrides a
    field that does not exist"* is findable and *"an override does not exist"*
    is not.  It is deliberately not a parameter of the operation: the operator
    needs the cells, and the label is for the person reading the error.

    **It takes a MAPPING, not a Stage**.  A stage is where overrides usually
    come from, but the operator needs only the cells: a sweep point and a pin
    are the same shape and neither is a stage.

    **It lives HERE, in floor 3, and not in an engine package**.  The body is
    entirely engine-agnostic — it reads the dataclass's own fields.
    ``generator.md`` § 7's rule (`architecture.md` A18): adding an engine
    adds records and a seam, and no shared code branches on its name.

    Two rules from § 4 shape what this returns, and both are about keeping a
    stage from becoming a special case:

    **R1 — one object is validated and rendered.**  What comes back is an
    ordinary engine config of the template's own class, so the validator and
    that engine's ``spec_for`` both take it unchanged.  Nothing
    downstream learns the word "stage".

    **R2 — a stage is validated as a resolved whole, never as a diff.**  Two
    overrides can each be reasonable and jointly wrong, so the caller hands
    the validator *this object*, with the stage's name only as a label.

    **A stage may name ANY field of the shared schema** (§ 1.2).  It is not a
    privileged four.  An override naming a field the schema does not have is
    refused **by name**, which is the half of § 6.6's preflight that
    ``molbuilder/task.py`` could not reach — it has no schema.

    A varied field the stage does *not* name keeps the template's value
    (§ 6.2's subset rule): omitting a key means "this stage is at the
    backbone value", which is what the table draws as a quiet cell.
    """
    known = {f.name for f in dataclasses.fields(type(template))}
    overrides = dict(overrides or {})

    # A NAME THAT IS NO FIELD, in the one sentence every door says
    # (`template.why_not_items`), so a description and a template get one
    # answer.
    from .template import template_settings, why_not_items
    said = why_not_items(overrides, known,
                         among=(template_settings(type(template))
                                if among is None else among),
                         note=(f".  A stage may override any field of "
                               f"{type(template).__name__}, but only a field "
                               f"of it"))
    if said:
        raise ValueError(f"{where + ': ' if where else ''}overrides: {said}.")

    # An override that arrived from JSON carries JSON's types, and JSON has
    # one number.  ``{"mesh_cutoff": 150}`` is an int where the field declares
    # float, which renders ``MeshCutoff 150 Ry`` where the same value written
    # ``150.0`` renders ``MeshCutoff 150.0 Ry`` -- the same number, a different
    # deck.  Widening int -> float is lossless, so it is done here and the deck
    # reads the same however the description spelled it.
    #
    # NOTHING LOSSY is done.  A WHOLE float where a count is declared narrows
    # (``8.0`` -> ``8``); ``100.7`` would have to be truncated, and a string
    # would quietly parse; both are the caller's mistake and are refused BY
    # NAME by the setting door (`engines/template.md` § 5.4), which is where
    # a wrong value belongs.  AND JSON HAS ONE SEQUENCE: ``kgrid`` is a
    # triple a description can only spell ``[4, 4, 1]``.  Both are the
    # door's one spelling, the catalogue's declared type deciding
    # (``template.spell``).
    from .template import items_of, spell
    items = items_of(type(template))
    widened = {k: spell(items[k], v) for k, v in overrides.items()}

    # ``replace`` builds a NEW object, so the template is untouched and every
    # stage resolves against the same backbone regardless of order.
    return dataclasses.replace(template, **widened)


def _label_for(base: str, point: Mapping[str, Any],
               stage: Optional[str] = None, *, engine: str) -> str:
    """The label in force for this element -- the one ``engine`` names its
    files by.

    A production run keeps the calculation's own label -- **a transport
    lead's is its own stem** (`kind_table.rung_label`, the one door;
    `job-contracts.md` § 2.1 rule 2).  **A trial is relabelled**, and that is
    structural rather than tidy: SIESTA finds its warm files by
    ``SystemLabel``, so a trial carrying the real run's label could read —
    or overwrite — the real run's ``.DM`` and ``.XV`` (`project-layout.md`
    § 2.3.2).
    """
    from .engine_table import engine as _engine
    from .paths import trial_label
    from .kind_table import rung_label
    base = rung_label(base, stage)
    label = base if not point else trial_label(base, point_token(point))
    rec = _engine(engine)
    if rec.longest_label is not None and len(label) > rec.longest_label:
        # REFUSED, never truncated (roadmap 7.10 M2, user 2026-08-24): an
        # engine that cuts the names of the files it writes states the
        # longest label it keeps whole (`execution/run-identity.md` § 3).
        # SIESTA cut the Au-BDT-Au sweep's 58-char trial labels to one
        # identical 50-char stem -- ELPA1STAGE and ELPA2STAGE trials differ
        # only past the cut, so the two identities COLLIDED, and only their
        # separate directories kept the runs apart.  A label that keys warm
        # files must survive the engine whole, or be refused where changing
        # it is still free.
        raise ResolveError(
            f"the label {label!r} is {len(label)} characters; {rec.words} "
            f"keeps a label whole in its file names only up to "
            f"{rec.longest_label} and cuts a longer one, which merges trial "
            f"identities (two Au-BDT-Au trials differing only in "
            f"ELPA1STAGE/ELPA2STAGE were cut to one stem, 2026-08-24).  "
            f"Shorten the calculation's label, or the sweep's axis values.")
    return label


#: The machine axes of a benchmark trial's point, in the order they are
#: spelled: ``G`` its GPUs, ``N`` its ranks in all, ``C`` each rank's cores
#: (`job-contracts.md` § 6.3) -- ``G0`` a CPU trial.
MACHINE_AXES = tuple(GRID_AXIS_LETTERS.values())


def point_token(point: Mapping[str, Any]) -> str:
    """A sweep coordinate as one filename-safe token — ``G1N4C6``.

    **One function, fed by data** — which is why a trial directory needs no
    naming rule of its own (`generator.md` § 5). Keys in the order the sweep
    declared them, because that is the order a person wrote and reading a
    directory listing should match the command they typed.

    **Concatenated, no inner separator** — `job-contracts.md` § 6.3 (the
    cross-layer authority) renders the benchmark's coordinate ``bench-G1N4C6``:
    the ``-`` announces ONE qualifier, so a separator inside the token would
    read as more of them.  The token is an identifier, never a parser target: what varied
    lives in ``ParameterSet.axes`` and each element's ``point``, as data.
    """
    parts = []
    _machine = MACHINE_AXES
    for k, v in point.items():
        slug = _flat(v)
        if k == "use_gpu" and GRID_AXIS_LETTERS["gpu_count"] in point:
            # A RIDER the machine coordinate already states (roadmap 7.10
            # M2): G0 IS use_gpu=False and G>=1 IS use_gpu=True -- spelling
            # both wrote 11 redundant characters into every trial name of
            # the Au-BDT-Au sweep and helped push its labels past SIESTA's
            # limit.  The fact stays in the point's DATA untouched.
            continue
        if k in _machine:
            part = f"{k}{slug}"
        else:
            # A value that names itself (ELPA1STAGE) needs no axis prefix.
            # Only a STRING value can: a number's slug names nothing bare
            # (and a float's spelled decimal point -- 300.5 -> "300p5" --
            # would sneak past a has-a-letter test), a bool's "True" names
            # the wrong thing, and a slug two axes share keeps both keys.
            _self_naming = (isinstance(v, str)
                            and any(c.isalpha() for c in slug)
                            and sum(1 for k2, v2 in point.items()
                                    if k2 not in _machine
                                    and _flat(v2) == slug) == 1)
            part = slug if _self_naming else f"{k}{slug}"
        if not _TOKEN_RE.fullmatch(part):
            # Values were slugged by ``_flat``, so what still fails here is
            # the AXIS name itself, or a value that slugged to nothing while
            # its axis is also empty -- caller errors, not user spellings.
            raise ResolveError(
                f"axis {k}={v!r} renders as {part!r}, which leaves the label "
                f"charset [A-Za-z0-9_] (the token "
                f"becomes a SystemLabel and a directory name, and `-` inside "
                f"it would announce a qualifier that is not there). Spell the "
                f"axis inside the charset, or drop the point.")
        parts.append(part)
    return "".join(parts)


#: One rendered part of the token. ``-`` is excluded on purpose: it is the
#: qualifier separator (§ 6.3).  A VALUE never reaches this check with one
#: -- ``_flat`` drops it (``ELPA-1Stage`` -> ``ELPA1Stage``, and ``-2`` ->
#: ``2``), the collision guard refusing two points that then read alike --
#: so what it refuses is an AXIS name outside the charset.
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+\Z")


def _flat(v: Any) -> str:
    # ``.`` is SPELLED (``p``) because a number's dot carries meaning; every
    # other out-of-set character is DROPPED (`job-contracts.md` § 6.3,
    # 2026-08-21): a value axis carries an engine's own spelling
    # ("ELPA-1Stage"), which the user cannot re-spell, so refusing it would
    # be unactionable.  Dropping is safe because `resolve` refuses two
    # points whose rendered labels collide (the guard in `resolve`).
    return _DROP_RE.sub("", str(v).replace(".", "p").replace(" ", ""))


_DROP_RE = re.compile(r"[^A-Za-z0-9_]")


def _card_read(request, stage):
    """Each value the run card ``stage`` runs at states (the calculation's
    with the rung's over it, `JobRequest.run_condition`), as
    ``(name, item, value, why)``: ``item`` the setting it names (``None``
    for a scheduler ask, and for a name that is no setting); ``why`` the
    setting door's refusal of it, else ``None`` and ``value`` spelled by
    the door (`engines/template.md` § 5.4) -- the one reading under
    :func:`card_values` and :func:`card_as_run`."""
    from . import template as _T
    from .job_request import LANE_ASKS
    engine, kind = str(request.engine), str(request.calculation)
    items = _T.items_of(engine=engine)
    for name, val in request.run_condition(stage).items():
        it = None if name in LANE_ASKS else items.get(name)
        why = (_T.accepts(it, val, "run_card", engine=engine, kind=kind,
                          stage=stage) if it is not None else None)
        yield name, it, (val if it is None or why else _T.spell(it, val)), why


def card_as_run(request, stage=None) -> dict:
    """THE RUN CARD A RUN TAKES, by name: every run setting at the value
    its card states -- spelled by the setting door where the door takes
    it, as stated where it does not (that refusal is :func:`card_values`'
    and the preflight's to say) -- else at the catalogue's one default
    (`template.default_of`), as :func:`resolve` lays its run settings; a
    scheduler ask its card states, as stated.  What stages compare to
    share one job (`group.card_shares`) and a benchmark reads of the
    calculation's card (`prep_inputs.bench_inputs`)."""
    from . import template as _T
    kind = str(request.calculation)
    taken = {it.name: _T.default_of(it, kind)
             for it in _T.select(_T.catalogue(), engine=str(request.engine))
             if _T.is_run_setting(it)}
    taken.update({name: val for name, _it, val, _why
                  in _card_read(request, stage)})
    return taken


def card_values(request, stage=None):
    """``{name: (item, value)}`` -- the run card a rung runs at (the
    calculation's with the rung's over it, `JobRequest.run_condition`),
    each value asked of the setting door in the run card's home and
    spelled by it (`engines/template.md` § 5.4); a scheduler ask (`time`,
    `domain`) with no item, as its reader spelled it.  Refused BY NAME, the
    first refusal as a `PrepError`: the preflight has listed them all
    before prep asks, so this is the backstop for a direct caller."""
    from . import template as _T
    from .job_request import LANE_ASKS
    from .jobset.errors import PrepError
    engine, kind = str(request.engine), str(request.calculation)
    out = {}
    for name, it, val, why in _card_read(request, stage):
        if it is None and name not in LANE_ASKS:
            # A NAME THAT IS NO SETTING, in the run card's one sentence --
            # the description's check says the same.  A setting a release
            # retired never reaches here: the job request's reader takes it
            # out, said (`job_request.family`).
            from .job_request import why_not_on_card
            raise PrepError(f"the run card: "
                            f"{why_not_on_card({name: val}, engine=engine, kind=kind)}.")
        if why:
            raise PrepError(f"the run card sets {name} = "
                            f"{_T.shown(val)}{why}.")
        out[name] = (it, val)
    return out


# THE RUN CARD'S TWO HALVES, split by the catalogue's own answer: a
# machine-answered item is the launch SHAPE (:func:`declared_run_shape`), any
# other a run setting over the catalogue's default (:func:`card_settings`) --
# each value read through the setting door (:func:`card_values`), so the two
# cannot disagree about what a name means.  The catalogue's words for a launch
# field are mapped to `Resources`' own by the one name map, `model.AS_RESOURCE`;
# an item whose name maps to no field is DROPPED.  The run's own wall and queue
# (`job-request.md` § 3.2a) are `Resources` fields under their own names.
def declared_run_shape(request, stage=None):
    """The run's LAUNCH SHAPE — the condition's machine items, as `Resources`
    fields.  ``{}`` when the condition states none.

    **A DIRECT MAP, because there is nothing to work out.** The template
    carries the physics (`template.md` § 5), the cards how the run runs; a
    launch value no card names is stated as a flag, or prep refuses the
    run (`architecture.md` § 5.2) -- nothing fills one in.  Not the grid's
    cells: `bench_inputs` is a sweep's own machinery.

    The device ask is a COUNT -- ``gpu:N`` -- and names no card: which card
    a node carries is the machine's business (`scheduler.md` R2a).  The count is the run card's
    own ``gpu_count``, on every engine, carried as stated: whether the run
    uses the GPU is its resolved ``use_gpu``, and the two are asked together
    by the prep entry, of the job it resolves (`prep.plan_stage`,
    `execution/gpu.md` G5).
    """
    out = {}
    for name, (it, val) in sorted(card_values(request, stage).items()):
        if it is None:
            # THE RUN'S OWN SCHEDULER ASK (`job-request.md` § 3.2a), spelled
            # by the job request's reader: not a catalogue item, and dropping
            # it would DROP a value a person typed.
            out[name] = val
            continue
        if not it.allocation or val is None:
            continue                    # a parameter, or unset on this rung
        field = AS_RESOURCE.get(name, name)
        if field == "gres":
            # The count, as the scheduler spells it -- its dialect's door.
            from .scheduler.quantities import canonical_gres
            out["gres"] = canonical_gres(str(val))
        elif field in _RESOURCE_FIELDS:
            out[field] = val
    return out


def card_settings(request, stage=None):
    """The run settings a run takes from the job request's cards --
    ``{name: (value, "stage_card" | "calc_card")}``: the condition's
    NON-machine items (:func:`declared_run_shape` takes the machine's), each
    with the card it came from (`job-request.md` § 4) -- ``None`` where a card
    leaves an optional one unset (§ 3.2).  With no ``stage``, the
    calculation's card alone -- what a benchmark's trials take (§ 3.4)."""
    entry = request.entry(stage) if stage is not None else None
    own = dict(entry.execution or {}) if entry is not None else {}
    return {k: (v, "stage_card" if k in own else "calc_card")
            for k, (it, v) in card_values(request, stage).items()
            if it is not None and not it.allocation}


__all__ = ["card_settings", "card_values", "card_as_run",
           "declared_run_shape",
           "ParameterSet", "ResolvedConfig", "ResolveError", "ALLOCATION_FIELDS",
           "MachineTranslation", "resolve", "point_token",
           "SET_AFTER", "BLANK_ANSWERED_BY", "said_by"]
