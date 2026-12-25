"""WHAT EACH STAGE OF A LADDER BUILDS ON, BY DEFAULT -- the ladder's rule,
floor 3 (`execution/architecture.md` § 2.1; `job-system.md` § 5.4).

Which ladder a kind has is read off its roles in the kind table
(`execution/architecture.md` § 3.3).  A stage of an independent ladder
continues from the stage before it, as the description resolves it (an
override ``restart: clean`` starts it from the structure); a linked kind's
stage builds on what its kind says -- the inputs its pair names, taken from
the rungs upstream (a transport rung's), or the stage its pair's rule says
it continues from (the kind table's ``continues``: a SIESTA displacement
sweep's later stage, the first, whose relaxation it takes over,
`engines/vibration.md` § 5.9; a *Refine Raman* stage, the first, whose force
constants it takes over, `engines/vibration-raman.md` § 3), else nothing of
another stage.  Read off the description and its template
(:func:`stage_before`) -- by prep, which records it on the stage's job
(`Job.continues_from`); a prepared stage's is what its prep recorded
(`continuation.source_stage`).  Which RUN of that stage is taken is the
layout's (`continuation.continuation_answer`).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Set


def inputs_of(task) -> Optional[Callable]:
    """``(task, stage) -> [(stage upstream, file)]`` -- which rung hands
    which file to which -- for a linked kind whose rungs take inputs: the
    part its pair names in the kind table (``inputs``), resolved here, the
    floor that asks; ``None`` for every other ladder."""
    from ..kind_table import part_of
    return part_of(str(task.calculation), str(task.engine), "inputs")


def inputs_by_upstream(task, stage: str) -> Dict[str, List[str]]:
    """``{stage upstream: [file, ...]}`` -- what ``stage`` takes from each
    rung (:func:`inputs_of`), in the ladder's order; empty for a stage that
    takes no input, and for every other ladder."""
    inputs = inputs_of(task)
    by: Dict[str, List[str]] = {}
    for up, fn in (inputs(task, stage) if inputs is not None else ()):
        by.setdefault(up, []).append(fn)
    return by


def upstream_of(task, stage: str,
                template_text: Optional[str] = None) -> Set[str]:
    """The stages ``stage`` builds on, as the description states it: the
    rungs its inputs come from (:func:`inputs_of`); else the stage it
    continues from (:func:`stage_before` -- an independent stage's stage
    before it, none for one set `restart: clean` or the first; a sweep's
    later stage's, or a *Refine Raman* stage's, first).  What a job's members may not do to each other
    (`group`) asks it."""
    inputs = inputs_of(task)
    if inputs is not None:
        return {src for src, _f in inputs(task, stage)}
    src = stage_before(task, stage, template_text)
    return {src} if src else set()


def independent(task) -> bool:
    """An INDEPENDENT ladder, whose stages continue one from another -- a
    kind without roles in the kind table (`job-system.md` § 5.4).  A linked
    stage, its kind's rungs named by role, builds on what its kind says:
    its inputs (:func:`inputs_of`), the stage its pair's rule says it
    continues from (:func:`stage_before`), or nothing of another stage."""
    from ..kind_table import kind
    return not kind(task.calculation).roles


def resolved_stages(task, template_text: Optional[str] = None) -> list:
    """``[(stage, resolved config)]`` of the described stages, as `prep`
    resolves them (`resolve.resolved_ladder`: template ⊕ stage overrides)
    -- from ``template_text`` as the verb read it (A16);
    ``[]`` with none."""
    from ..resolve import resolved_ladder
    if template_text is None:
        return []
    return resolved_ladder(template_text, task)


def stage_config(task, stage: str, template_text: Optional[str] = None):
    """``stage``'s resolved config (:func:`resolved_stages`), or ``None``."""
    from ..identity import stage_key
    return next((c for n, c in resolved_stages(task, template_text)
                 if stage_key(n) == stage_key(stage)), None)


def stage_before(task, stage: str,
                  template_text: Optional[str] = None) -> Optional[str]:
    """The stage ``stage`` continues from by default -- the one
    before it in the ladder, resolved as `prep` resolves it (template ⊕
    stage overrides, so an override's ``restart: clean`` is read); a
    linked kind's stage, the one its pair's rule names (the kind table's
    ``continues``: a displacement sweep's later stage and a *Refine Raman*
    stage, its first, `engines/vibration.md` § 5.9,
    `engines/vibration-raman.md` § 3) -- or ``None``: any other linked stage,
    the first stage, one that starts clean, one the description does not hold
    (which prep refuses at its checkpoint 2).  The rule from the description:
    prep resolves it once and records it on the stage's job
    (`Job.continues_from`); every reader asks the one door, which reads that
    once the stage is prepared (`continuation.source_stage`)."""
    from ..identity import continues
    if not independent(task):
        # THE PAIR'S RULE (its kind-table ``continues``), resolved here as
        # `inputs_of` resolves its part and asked of the phases each stage
        # runs and takes over as prep resolves it (its ``phases`` and
        # ``carried`` parts).
        from ..kind_table import part_of
        kind_, engine = str(task.calculation), str(task.engine)
        rule = part_of(kind_, engine, "continues")
        if rule is None:
            return None
        phases = part_of(kind_, engine, "phases")
        carried = part_of(kind_, engine, "carried")
        return rule([(n, phases(c), carried(c))
                     for n, c in resolved_stages(task, template_text)],
                    stage)
    ladder = resolved_stages(task, template_text)
    names = [n for n, _c in ladder]
    if stage not in names:
        return None
    i = names.index(stage)
    if i == 0 or not continues(ladder[i][1]):
        return None
    return names[i - 1]


def fresh_stages(calculation: str, engine: str) -> tuple:
    """THE LADDER A NEW DESCRIPTION STARTS WITH, before it is numbered --
    the one rule, asked by `molbuilder describe` and by the hand-over the
    parameter tabs send (`web/handover-procedure.md`): the pair's ladder,
    each stage with no overrides (its record's ``ladder`` -- a transport
    calculation's rungs; a vibration's one stage, `engines/vibration.md`
    § 2.2, `engines/vibration-siesta-run.md`); else the ordinary start -- ONE
    stage carrying no overrides, the calculation that is just the template
    (`engines/stages.md` § 6.5), named by the shared ladder vocabulary."""
    from ..config.stages import STAGE_NAMES
    from ..kind_table import pair
    from ..task import Stage
    own = pair(calculation, engine)
    if own is not None and own.ladder:
        return tuple(Stage(name=n, overrides={}) for n in own.ladder)
    return (Stage(name=STAGE_NAMES[1], overrides={}),)


def _named_tiers(table, where: str) -> tuple:
    """A TIER TABLE ``{tier: {item: value}}`` as ``(tier, name, values)``
    in order, each tier named by the shared ladder vocabulary
    (`config.stages.STAGE_NAMES`) -- an engine's presets or a pair's own;
    a tier the vocabulary does not name is refused naming ``where``
    (`execution/architecture.md` § 3.3)."""
    from ..config.stages import STAGE_NAMES
    from ..kind_table import KindTableError
    bad = sorted(set(table) - set(STAGE_NAMES))
    if bad:
        raise KindTableError(
            f"{where}: tier {bad[0]!r} is not one of the ladder's "
            f"({', '.join(str(k) for k in sorted(STAGE_NAMES))})")
    return tuple((tier, STAGE_NAMES[tier], dict(table[tier]))
                 for tier in sorted(table))


def engine_tiers(engine: str) -> tuple:
    """EVERY TIER OF ``engine``'s LADDER, ``(tier, name, values)`` -- its
    stage presets (the engine record's ``presets``) named by the shared
    ladder vocabulary, in order: what a ladder's stage is filled from."""
    from ..engine_table import stage_presets
    return _named_tiers(stage_presets(engine), f"engine {engine} presets")


def tiers_of(calculation: str, engine: str) -> tuple:
    """THE TIERS A CALCULATION IS OFFERED, ``(tier, name, values)`` in
    order -- the one door (`execution/architecture.md` § 3.3,
    `engines/tuning.md` § 4): its pair's own (the kind table's ``presets``
    -- a SIESTA vibration's optical cutoff); none for a pair with a ladder
    of its own and no tiers of its own (a PySCF vibration, a transport
    calculation); else its engine's (:func:`engine_tiers`).  Asked by Task
    setup's preset menu and by the stage table's starting columns
    (:func:`fresh_varies`).

    Each tier is checked as it is resolved -- its number one of the ladder
    vocabulary's, each item one a stage of this kind may hold, at a value
    its declaration takes (`template.accepts`, the setting door) -- and a
    tier that is not is refused naming the pair, the tier and the item:
    a tier that half-applied would be worse than one that refused
    (`web/task-setup.md` § 9)."""
    from .. import template as _T
    from ..kind_table import KindTableError, pair, part_of
    pair_presets = part_of(calculation, engine, "presets")
    if pair_presets is not None:
        where = f"[{calculation}.on.{engine}] presets"
        tiers = _named_tiers(pair_presets, where)
    else:
        pair_record = pair(calculation, engine)
        if pair_record is not None and pair_record.ladder:
            return ()
        tiers = engine_tiers(engine)
        where = f"engine {engine} presets, offered to {calculation}"
    cat = _T.catalogue()
    for _tier, name, values in tiers:
        for item, value in values.items():
            try:
                it = _T.one(cat, item, engine=engine)
            except KeyError:
                it = None
            clause = (", which is no setting of this engine" if it is None
                      else _T.accepts(it, value, "override", engine=engine,
                                      kind=calculation))
            if clause:
                raise KindTableError(
                    f"{where}: the {name} tier sets {item} = "
                    f"{_T.shown(value)}{clause}")
    return tiers


def fresh_varies(stages, calculation: str, engine: str) -> tuple:
    """What a fresh ladder VARIES -- the columns the stage table starts
    with (`engines/stages.md` § 1.3): `task.varies_for` over its stages'
    overrides, then each key of the tiers the calculation is offered
    (:func:`tiers_of`), first seen first, its cells empty -- a SIESTA
    vibration's optical cutoff, an optimization's tiered settings, a
    transport calculation's nothing.  The one rule every writer of a fresh
    description asks: `molbuilder describe`, a transport calculation's
    describe and the hand-over (`proposed_varies`, which its proposal
    states)."""
    from ..task import varies_for
    return varies_for([*(st.overrides for st in stages),
                       *(values for _t, _n, values
                         in tiers_of(calculation, engine))])


def engine_ladder(engine: str, strategy: str = "publishable") -> list:
    """``engine``'s SHIPPED LADDER as ``Stage`` objects -- the one ladder rule
    for every engine (`engines/stages.md` § 1.1a, § 2): one stage per tier of
    its presets (:func:`engine_tiers`), each carrying that tier's values as
    its ``overrides``, the tiers the named strategy picks
    (`config.stages.STAGE_STRATEGY_PRESETS`).  No ``restart`` among them: a
    rung's position does not answer *is there anything to continue from* --
    the folder does, at run time (`run-identity.md` § 4 rule 3).
    :class:`ValueError` names an unknown strategy and the ones there are."""
    from ..config.stages import STAGE_STRATEGY_PRESETS
    from ..engine_table import engine as engine_record
    from ..task import Stage
    if strategy not in STAGE_STRATEGY_PRESETS:
        raise ValueError(
            f"unknown {engine_record(engine).words} stage strategy "
            f"{strategy!r}; choose from: "
            f"{', '.join(sorted(STAGE_STRATEGY_PRESETS))}")
    enables = STAGE_STRATEGY_PRESETS[strategy]
    return [Stage(name=name, overrides=values)
            for i, (_tier, name, values) in enumerate(engine_tiers(engine))
            if i < len(enables) and enables[i]]


__all__ = ["engine_ladder", "engine_tiers", "fresh_stages", "fresh_varies", "independent", "inputs_of",
           "resolved_stages", "stage_before", "stage_config", "tiers_of", "upstream_of"]
