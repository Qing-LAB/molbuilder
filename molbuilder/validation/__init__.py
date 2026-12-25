"""Pre-emission validation -- every engine's and every kind's checks, one gate.

The machinery lives in ``docs/science/validation.md``.  Every deck is
rendered by ``script_emit.render_deck``, which calls :func:`validate`
before a line is written -- a transport rung's too; errors block emission,
warnings print to stderr.

Design principles realised by this module:

  * **Principle #1** ("the dataclass is the lingua franca"):
    config-field validators (range / `validate=` callable) are read
    off ``dataclasses.field(metadata=...)`` -- no parallel lookup
    table, so adding a new field with a range is a one-line change
    to the dataclass.

  * **Principle #6** ("pre-emission geometry validation"): every
    structure-side check from the table is enforced here, before any
    SIESTA / PySCF text is emitted.

The output is a ``List[Issue]``.  Callers decide what to do with it;
:func:`report` is the "raise errors, print warnings to stderr"
helper ``script_emit.render_deck`` uses.

Package layout (see ``docs/science/validation.md`` § 7):

* :mod:`molbuilder.validation.geometry`  — engine-agnostic geometry
* :mod:`molbuilder.validation.metadata`  — dataclass-field driven
* :mod:`molbuilder.validation.chemistry` — the shared chemistry rules, the
  electronic state's one family among them
* :mod:`molbuilder.validation.sidecar`   — frozen-atoms / region INFO
* :mod:`molbuilder.validation.siesta`    — SIESTA's validator, the part its
  engine record names
* :mod:`molbuilder.validation.pyscf`     — PySCF's validator, likewise
"""

from __future__ import annotations

import sys
from contextvars import ContextVar
from typing import List, Optional, Tuple

import numpy as np

from ..issues import Issue, ValidationError
from ..structure import Structure

# The checks this entry point runs.
from .chemistry import check_electronic_state, check_species_labels
from .geometry import validate_geometry
from .metadata import (check_fixed_on_every_rung, check_inactive, inactive_settings,
                       check_values, validate_config_metadata,
                       not_carried_by)


# --------------------------------------------------------------------- #
#  Top-level entry point                                                #
# --------------------------------------------------------------------- #


def _structure_declares_a_box(struct: Structure) -> bool:
    """True when this structure asks for a unit cell at all (F4).

    ``resolve_cell()`` will happily hand back a bare bounding box for a
    gas-phase molecule that never asked for one -- and for a PLANAR molecule
    (water, benzene) that box has zero thickness, so a determinant check on it
    reports a degenerate cell for a calculation that has no cell.  PySCF /
    Spectra are gas-phase: there is no lattice to check.

    A box is declared by an explicit ``cell``, a vacuum the structure STATES
    (any value, including all-zero), or a non-isolated axis kind (periodic /
    transport).  Anything else is a molecule in free space: the geometry's
    cell-dependent checks have nothing to say about it, and of its box the
    one checker says one thing, that the default sized it
    (`cell.vacuum_defaulted`, `science/validation.md` F4)."""
    if struct.cell is not None:
        return True
    if struct.vacuum is not None:
        # STATING one is the declaration -- including an all-zero triple, which
        # means "no gap, deliberately" and is a real (and unusable) box rather
        # than an absence.
        return True
    return any(k != "isolated" for k in struct.axis_kind)


def structure_findings(struct: Structure, *,
                       cell: Optional[np.ndarray] = None,
                       engine: Optional[str] = None) -> List[Issue]:
    """THE STRUCTURE'S OWN FINDINGS (:func:`_the_structure`'s) -- what
    `molbuilder validate` says with no engine named, and :func:`validate`
    first: the box's, then the geometry's (:func:`box_and_geometry`)."""
    _, box, geometry = _the_structure(struct, cell=cell, engine=engine)
    return box + geometry


def box_and_geometry(struct: Structure
                     ) -> "Tuple[List[Issue], List[Issue]]":
    """:func:`structure_findings` in its two halves, ``(the box's, the
    geometry's)`` -- for a surface that says something of its own between
    them: the editor's answer says the cell door's seam verdict after the
    box's conditions and before the geometry's advice (`web/molview.md`
    § 6.8)."""
    _, box, geometry = _the_structure(struct, cell=None, engine=None)
    return box, geometry


def _the_structure(struct: Structure, *, cell: Optional[np.ndarray],
                   engine: Optional[str]
                   ) -> "Tuple[Optional[np.ndarray], List[Issue], List[Issue]]":
    """``(box, its findings, the geometry's)`` -- THE STRUCTURE'S OWN
    FINDINGS -- its box's facts (`cell.check`) and its geometry's
    (:func:`validate_geometry`) -- the structural half of
    :func:`validate`, which asks it first.  ``engine`` names who will
    compute on it, and so which of the box's findings it hears
    (`cell.box_findings_for`); ``None`` -- `molbuilder validate` with no
    engine -- is whatever will be run on it, every fact of the box: a box
    that is no box (`cell.no_volume`, `cell.unresolvable`) is an error on
    every road (`science/overview.md` § 4, *Cell & periodicity*:
    *representability is blocking*).  ``cell`` as :func:`validate` takes it
    (F4: omitted, the structure's own, when it declares one); ``box`` is the
    one every engine's and kind's check then reads -- resolved, and ``None``
    for an engine that computes in no box."""
    issues: List[Issue] = []
    # WHETHER THE ENGINE COMPUTES IN THE BOX (`model/structure-periodicity.md`
    # § 2.1): PySCF builds a molecule in free space, so the
    # box's advice about a calculation in it -- vacuum, images, faces -- is
    # not its.
    # What binds every engine it still hears (`cell.box_findings_for`).
    from ..cell import box_findings_for, computes_in_cell
    in_cell = computes_in_cell(engine)
    # F4: resolve the structure's own box when the caller passed none, so the
    # cell-dependent checks cannot go silent on an omitted argument.  A
    # structure that cannot resolve a cell (a periodic axis with no explicit
    # lattice, an empty structure) says so as `info` rather than skipping in
    # silence -- the contract forbids a check disappearing without a trace.
    if cell is None and _structure_declares_a_box(struct):
        try:
            cell = struct.resolve_cell()
        except Exception as exc:              # noqa: BLE001 -- reported, not raised
            cell = None
            issues.append(Issue(
                "info",
                f"cell-dependent checks (volume, determinant, image distance) "
                f"were skipped: this structure has no resolvable cell ({exc})",
                "cell.unresolved"))

    # THE STRUCTURAL CELL FACTS, from the one checker, as the engine hears
    # them (`cell.box_findings_for`).  As Issues they reach the editor, the
    # preflight panel and the CLI alike, and `report()` turns the
    # error-severity ones into the refusal the emit doors already promise.
    # A box the structure does not declare is the default's, and that is the
    # one fact the checker states of it (`cell.vacuum_defaulted`): a number
    # the person did not choose sizes the box an engine computing in one
    # uses, and an engine in free space does not hear it.
    # ``cell`` here is the box that will actually be EMITTED -- a generator may
    # have chosen one that differs from the structure's, and judging the
    # structure's instead would answer about a box nobody runs.
    from ..cell import check as _check_cell, resolve as _resolve_cell
    issues += box_findings_for(
        engine, _check_cell(_resolve_cell(struct, box=cell)))

    # ...and the geometry's own measurements of the box (images, volume) are
    # a calculation in a cell's too.
    if not in_cell:
        cell = None
    return cell, issues, validate_geometry(struct, cell)


def validate(struct: Structure, cfg, *,
             calculation: str,
             stated,
             cell: Optional[np.ndarray] = None,
             dest_dir: "Optional[object]" = None,
             design: "Optional[Structure]" = None,
             k_meshes=None,
             rung: Optional[str] = None) -> List[Issue]:
    """Run every applicable validation check and return the findings.

    Parameters
    ----------
    struct
        The Structure about to be emitted.
    cfg
        An engine's config -- the class its record in the engine table
        names (`engine_table.engine_of_config`); any other is refused.
    calculation
        The described KIND this configuration is for -- always stated:
        nothing judges a configuration as an optimization because nobody
        said otherwise.  The kind's own science joins the same pass -- the
        part its record in the kind table names (``validator``), a step of
        the pipeline, not a hook a caller may forget: the deck conductor
        reads the kind off the spec (a declared fact) and every calculation
        type flows through this one function.
    stated
        The settings whose value the person stated (a form's from
        `template.stated_config`, a rung's from `resolve`,
        ``ResolvedConfig.stated``; `template.stated_items`) -- always
        given: a value that enters nothing here is said only where the
        person stated it, and a default -- not chosen, or the cited run's --
        whatever it holds, is nobody's statement.
    cell
        Optional pre-computed (3, 3) lattice the generator is going
        to use.  **Omit it and the gate resolves the structure's own
        cell** (``struct.resolve_cell()``) -- clause F4 of the
        delivery contract (science/validation.md 4.1): a check must
        never be silently skipped because a caller forgot an
        argument.  Pass it only to validate a cell that differs from
        the structure's (a generator overriding the box); an explicit
        ``cell`` still wins.
    dest_dir
        Optional destination directory hint -- the path the user is
        about to save the rendered .fdf into.  Used by the SIESTA
        validator to resolve dest-relative ``cfg.psml_lib`` paths
        (the portable form the web Save handler persists).  When
        None, dest-relative paths fall back to projects/-anchored
        resolution; the file-existence check may then misfire and is
        downgraded to a WARN.

    design
        The structure AS THE PERSON HOLDS IT, when ``struct`` is the placed
        copy a deck writes (its validation subject: the coordinates plus the
        engine offset).  A fact recorded ABOUT the file -- the relaxation
        record's geometry fingerprint -- is judged against these, because a
        placement is a rigid shift the record never saw.  None means ``struct`` is the file.
    k_meshes
        The k-point meshes the deck writes (`kmesh.mesh_for`,
        `engines/siesta.md` § 6.1), when its spec built them: a transport
        rung's depend on the rung, which the configuration alone cannot say.
        None derives the one this configuration writes, through the same
        door.

    The returned list is in deterministic order: generic geometry
    checks first, generic config-field checks next, then engine-
    specific checks.  Callers can sort / filter as they please.

    This is THE single validation gate: an engine's checks are the part its
    record in the engine table names (``validator``), a kind's science the
    part its record in the kind table names, so a caller runs
    ``validate(struct, cfg, calculation=..., stated=...)`` once instead of
    hand-concatenating a separate engine ``preflight()`` (the cross-tab
    silent-skip class the backend-architecture review flagged; V1/V2;
    `architecture.md` § 3a.5, *One pass for every engine and kind*).  What
    every check reads is worked out HERE, once -- the config's engine, the box,
    the electronic state -- and handed to each.
    """
    from ..chemistry import every_label_resolves
    from ..electronic_state import electronic_state
    from ..engine_table import engine as _engine_rec, engine_of_config
    from ..kind_table import kind as _kind, part
    engine = engine_of_config(cfg)
    kind = _kind(calculation)
    # THE BOX, worked out once with the structure's findings, and the one
    # every check below reads.
    cell, issues, geometry = _the_structure(struct, cell=cell, engine=engine)
    issues += geometry
    # THE ELECTRONIC STATE THE DECK WILL BE WRITTEN FROM, once
    # (`science/chemistry-correctness.md` § 2a) -- ``None`` where a species
    # label names no element: the state is an electron count, and the label
    # check owns that finding.  A kind this engine does not run has none:
    # the kind table's one door refuses it, naming the engines.
    kind.on(engine)
    state = (electronic_state(struct, cfg, kind=calculation)
             if every_label_resolves(struct) else None)
    # WHAT MAY STAND FOR EACH ITEM ON THIS KIND, asked first so a refused
    # value's range warning can stand aside (`engines/template.md` § 5.3):
    # a component the kind fixes, a choice it does not offer -- a relaxer a
    # vibration cannot relax with -- a value past a hard limit -- a
    # displacement SIESTA divides by.  Reported after the metadata's own, in
    # the order this function has always emitted.
    refusals = check_values(cfg, calculation, engine)
    refused = frozenset(i.where.split(".", 1)[1] for i in refusals)
    # ...AND WHAT ENTERS NOTHING HERE -- a greyed-out field's (`engines/
    # template.md` § 6.2a, `active_when`): said once below, and no advice is
    # given about it -- no recommended range, no probe's displacement.  A
    # value refused, and a setting waiting on it, draw that refusal alone.
    inactive = inactive_settings(cfg, calculation, engine, refused=refused)
    # THE RANGE WARNINGS take this place in the list, worked out once every
    # other finding is in (below): one value, one finding.
    ranges_at = len(issues)
    # WHAT EVERY RUNG FIXES ALIKE (`engines/template.md` § 6.4): a config
    # that skipped `resolve` holds whatever its caller put there.
    issues += check_fixed_on_every_rung(cfg, calculation, engine)
    issues += refusals
    # A VALUE THAT ENTERS NOTHING HERE: said once.
    issues += check_inactive(cfg, inactive, stated=stated)
    # THE ELECTRONIC STATE, judged by its one family of findings, for every
    # engine and every kind.
    issues += check_electronic_state(struct, cfg, calculation=calculation,
                                     engine=engine, state=state,
                                     stated=stated)
    # A JUNCTION, WHERE THE KIND'S DECK RELAXES IT (`science/validation.md`
    # § 7; the kind table's ``relaxes``): a lead must come through the
    # relaxation unmoved, and its transport boundary keeps a layer's room.
    # Asked HERE, where it is cheap -- the compose-time check of a MOVED lead
    # runs after the relaxation is paid for.  These checks warn.  They never
    # stop a run.  A vibration's held atoms are its own question; a transport
    # rung relaxes nothing, and its kind says the boundary itself.
    if kind.relaxes:
        from .sidecar import (check_electrode_labels_are_frozen,
                              check_junction_boundary)
        issues += check_electrode_labels_are_frozen(struct,
                                                    calculation=calculation)
        issues += check_junction_boundary(struct, cell, vacuum=False)
    # A SPECIES LABEL NAMES AN ELEMENT, whichever engine runs it -- a deck
    # writes the atomic number beside it.  Said here once, readably, rather
    # than raised from inside a deck writer.
    issues += check_species_labels(struct, engine=engine)

    # THE ENGINE'S AND THE KIND'S OWN CHECKS, each handed what the gate
    # worked out.  Extra kwargs (dest_dir / design) are forwarded only when
    # set; every validator accepts **_ and ignores the ones it doesn't use.
    engine_kw = {"engine": engine, "state": state}
    if dest_dir is not None:
        engine_kw["dest_dir"] = dest_dir
    if design is not None:
        engine_kw["design"] = design
    # THE K-POINT MESH(ES) THE DECK WRITES (`engines/siesta.md` § 6.1), when
    # the spec built them -- a transport rung's are its rung's, which the
    # configuration alone cannot say.  Absent, the SIESTA validator derives
    # the one this configuration writes, through the same door.
    if k_meshes is not None:
        engine_kw["k_meshes"] = tuple(k_meshes)
    # THE RUNG this deck is, when the rung's spec says (`transport/deck.py`'s
    # `validate_subject`, as the k-meshes arrive): a kind's rule that holds
    # on one rung alone -- the transmission's window -- is keyed on it.
    if rung is not None:
        engine_kw["rung"] = str(rung)
    # ...AND WHAT THE ONE PER-VALUE DOOR REFUSED, so a check on a value
    # built from a refused one stands aside: a value refused draws that
    # refusal alone (`engines/template.md` § 5.3).
    engine_kw["refused"] = refused
    engine_kw["inactive"] = frozenset(inactive)
    # ...AND WHICH VALUES THE PERSON STATED: a check that says a value does
    # nothing says it of a statement, never of a default.
    engine_kw["stated"] = frozenset(stated)
    # The KIND rides along so an engine validator can defer a family the
    # kind's own science owns (the double-fire dedup, ruled 2026-08-21:
    # one fact, one finding -- on a vibration deck the grid and frozen-atom
    # verdicts are the kind's).  The
    # charge and spin are neither's: they are the electronic state's one
    # family, asked once above for every engine and kind.  Validators that
    # do not branch on it ignore it through **_.
    engine_kw["calculation"] = calculation
    rec = _engine_rec(engine)
    engine_fn = part(rec.validator, record=f"engine {engine}",
                     key="validator")
    issues += engine_fn(struct, cfg, cell, **engine_kw)

    # The CALCULATION KIND's own science — the same step, the part its
    # record in the kind table names (``validator``; an optimization's
    # science IS the engine validators above).  A kind that declares one
    # cannot have it forgotten, because every deck route ends in this
    # function.
    ref = kind.validator
    if ref is not None:
        kind_fn = part(ref, record=f"kind {calculation}", key="validator")
        issues += kind_fn(struct, cfg, cell, **engine_kw)
    # A VALUE OUTSIDE ITS RECOMMENDED RANGE, warned -- unless the same fact
    # is already said of it (`science/validation.md` § 7: one fact, one
    # finding): an engine's own floor, said as information, or a rung that
    # relaxes in no step, said by the description's own check; or the rung
    # does not read it (an item judged only where it is read,
    # `template.reads`).  A warning of another fact about the value -- a
    # count on an axis that does not repeat -- leaves its range warned.
    issues[ranges_at:ranges_at] = validate_config_metadata(
        cfg, refused=refused | _spoken_of(issues, cfg, calculation, engine,
                                          rung),
        foreign=not_carried_by(engine, calculation),
        inactive=frozenset(inactive) | _unread_on(cfg, calculation, engine,
                                                 rung))
    return issues


def _spoken_of(issues, cfg, calculation: str, engine: str, rung) -> frozenset:
    """The settings whose range is already said: one an engine's own floor
    is said of, as information (the user, 2026-11-02: an engine's stop is
    said, never refused), and ``relax_steps`` where the description's own
    check says this rung relaxes in no step
    (`validation.stages.check_a_relaxation_takes_a_step`)."""
    from .stages import check_a_relaxation_takes_a_step
    named = {i.where.split(".", 1)[1] for i in issues
             if i.severity == "info"
             and (i.where or "").startswith("config.")}
    named |= {i.where.split(".", 1)[1]
              for i in check_a_relaxation_takes_a_step(
                  [(rung or "", cfg)], engine=engine, kind=calculation)}
    return frozenset(named)


def _unread_on(cfg, calculation: str, engine: str, rung) -> frozenset:
    """The settings the rung ``rung`` does not read (`template.reads`) --
    none without a rung."""
    if rung is None:
        return frozenset()
    from ..template import items_of, reads
    return frozenset(name for name, item in items_of(cfg).items()
                     if not reads(item, engine, calculation, str(rung)))


#: Where :func:`report` writes when it is given no stream: this context's
#: own, set by a caller for the span of one act -- `prep` shows a sweep's
#: repeated warnings once -- and ``sys.stderr`` when none is.  A context
#: variable, never ``sys.stderr`` swapped: the server preps on several
#: threads at once, and a swap one thread puts back is another's (W55 D8).
REPORT_STREAM: "ContextVar" = ContextVar("report_stream", default=None)


def report(issues: List[Issue], *,
           raise_on_error: bool = True,
           stream=None) -> None:
    """Print warnings and advisories to stderr; raise ValidationError on
    errors -- or, with ``raise_on_error`` off, print them too.

    The two-pass shape (findings first, then maybe-raise) lets the
    user see *all* of them even when an error is also present --
    helpful when triaging a misconfigured run.

    **`info` is printed too**: `science/validation.md` R4 is explicit: *"no
    surface downgrades a severity to keep a screen quiet, and the CLI prints
    the same three."*  Errors raise rather than print, which is R4's own
    distinction and not a downgrade; a caller that does not raise -- the
    build commands, which write what was built -- has them printed, never
    dropped (an `O.O` SMILES built with its atoms on top of each other said
    nothing until 2026-11-18).
    """
    if stream is None:
        stream = REPORT_STREAM.get() or sys.stderr
    for i in issues:
        if i.severity in ("warn", "info") or not raise_on_error:
            tag = f" [{i.where}]" if i.where else ""
            print(f"{i.severity}{tag}: {i.message}", file=stream)
    errors = [i for i in issues if i.severity == "error"]
    if errors and raise_on_error:
        raise ValidationError(issues)


__all__ = ["validate", "report", "structure_findings", "box_and_geometry"]
