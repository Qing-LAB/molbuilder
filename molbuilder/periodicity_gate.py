"""The frame-contract gate — structure-periodicity.md § 6.1 / § 6.2.

MODULE  periodicity_gate (L1; imports structure and issues, and cell when
        it asks)
ROLE    the ONE place periodicity state is defaulted and validated
USED-BY web/blueprints/build.py (the unified periodicity door), _shared and
        modify, tests/test_periodicity_gate.py

Contract (§ 6.1, decided 2026-07-29): the .xyz/.molstruct.json pair is the
only truth; resolved values are views and are never written back; NOTHING
here rewrites stored state.  The three box states below govern STORED state
(load/save) -- for each state the pair can hold, whether it is legal and what
the user is told; ``apply_edit`` below governs LIVE edits per the § 6.2 v3
regime model:

  DERIVED regime: {structure size, vacuum, axis_kind} => the cell is a
  computed view.  The single-field ``vacuum`` / ``axis_kind`` ops RESET to
  this regime (explicit cell + stated origin cleared), and their receipt
  says so; on the Cell page it is the Derived / Explicit switch that does.

  MANUAL regime: an explicit cell demotes vacuum to reference-only; the
  atoms are centred in it by the rule unless the person assigns the box's
  origin (``box_corner``).  Upstream edits never silently contradict
  downstream state -- they reset it, loudly.

  Nothing on the Cell page moves atoms.  The engine gets them placed at
  emission (model/structure-periodicity.md § 6.0).

Three box states (model/structure-periodicity.md § 6.0).  Every one
is legal -- the gate reports, it does not repair:

  | stored state                 | what is said                              |
  |------------------------------|-------------------------------------------|
  | no cell                      | derived; vacuum authoritative             |
  | explicit cell                | the rule centres the atoms; nothing to    |
  |                              | store, `cell.unfittable` if they cannot fit |
  | explicit cell + an origin    | the person's, kept verbatim; atoms it     |
  | assigned                     | leaves outside are warned, never moved    |

WHERE THE BOX SITS is the engine offset's (`model/structure-periodicity.md`
§ 6.0): the rule centres the atoms in the cell unless the structure STATES an
offset, and the person states one through ``box_corner`` -- the corner they
type or pick, stored as ``engine_offset = −corner``, on a typed cell only.
Nothing here derives a corner and nothing is materialised: what is stored is
exactly what the person set, and absent means the rule.

Notices (the machine-readable half of the contract).  Every entry is
the wire row ``web/web-api.md`` § 1 defines (:func:`_wire`): the finding's
own wire object, ``about``, and ``condition: true`` on a row the structure
check gave -- every verdict :func:`validate_periodicity` returns among them
(``web/molview.md`` § 6.8).  ``where`` is the stable id ``Issue`` carries, because the conditions come
from ``cell.check`` and a finding has to be identifiable without reading its
prose; ``about`` is the subject, which is what decides where it is shown.
Callers surface notices; they never parse the message text.

No notice marks a correction: clause 1 forbids writing a resolved value back,
so there is no correction to mark.

Errors vs notices.  ``ValueError`` (mapped to HTTP 400 by the door) is raised
for a malformed payload, and for any error-severity finding ``cell.check``
returns -- this module does not decide WHICH states those are, it asks
(``_refuse_on_error``).  Everything else — including a box that does not contain its atoms under a
user-owned origin — is a notice, never an exception: the gate reports, the
user decides.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .issues import Issue
from .persist import unknown_keys
from .structure import (AXIS_KINDS, OFFSET_BY_PERSON, PERIODIC_NEEDS_A_CELL,
                        Structure)


#: The ops the unified door accepts (§ 6.2 v3).  ``box_corner`` assigns the
#: box's origin (§ 6.0, *A stated offset*); with a ``null`` payload it is the
#: *Automatic* button.
OPS = ("vacuum", "axis_kind", "cell", "box_corner", "block")

#: The keys ``block`` accepts, which are exactly § 6.2's cell -- the vectors,
#: the anchor, how each axis is treated, how much vacuum an isolated axis gets.
#: Named once so the door and its refusal cannot disagree about the set.
_BLOCK_KEYS = ("cell", "box_corner", "axis_kind", "vacuum")

#: THE ORIGIN'S PAIRING RULE in the one sentence every op that meets it says
#: (the periodic axis's is the structure's, `PERIODIC_NEEDS_A_CELL`).
_ORIGIN_ON_A_TYPED_CELL = ("an origin is assigned on a typed cell only -- a "
                          "box sized from the vacuum keeps its vacuum a "
                          "per-side gap")


# --------------------------------------------------------------------- #
#  ONE READER PER FIELD of § 6.2's cell -- the block and the single-field #
#  ops read each field through it, so one value meets one rule and one    #
#  sentence whichever op carried it.                                     #
# --------------------------------------------------------------------- #

def _read_axis_kind(raw: Any) -> Tuple[str, ...]:
    """Three axis kinds, each one of :data:`structure.AXIS_KINDS`."""
    kinds = tuple(str(k) for k in (raw or []))
    if len(kinds) != 3 or any(k not in AXIS_KINDS for k in kinds):
        raise ValueError(f"axis_kind must be 3 of {'|'.join(AXIS_KINDS)}")
    return kinds


def _three_numbers(raw: Any) -> Optional[List[float]]:
    """``raw`` as three numbers, each read as every door reads one
    (`units.finite_number`: never a truth value, a text, NaN or an
    infinity), or ``None`` when it is not three of them."""
    from .units import finite_number
    if isinstance(raw, (str, bytes)):
        return None
    try:
        got = [finite_number(x) for x in raw]
    except TypeError:
        return None
    return got if len(got) == 3 and None not in got else None


def _read_cell(raw: Any) -> Optional[np.ndarray]:
    """A 3x3 lattice in Å, or ``None`` -- no typed cell."""
    if raw is None:
        return None
    try:
        rows = [_three_numbers(row) for row in raw]
    except TypeError:
        rows = []
    if isinstance(raw, (str, bytes)) or len(rows) != 3 or None in rows:
        raise ValueError("cell must be a 3×3 matrix of numbers (Å)")
    return np.asarray(rows, dtype=float)


def _read_corner(raw: Any) -> Optional[List[float]]:
    """The box's corner in Å, or ``None`` -- Automatic."""
    if raw is None:
        return None
    corner = _three_numbers(raw)
    if corner is None:
        raise ValueError("the origin must be 3 numbers (Å), or null for "
                         "Automatic")
    return corner


def _read_vacuum(raw: Any) -> Optional[List[float]]:
    """A vacuum per axis in Å, or ``None`` -- none set (the default gap)."""
    if raw is None:
        return None
    vac = _three_numbers(raw)
    if vac is None or any(x < 0 for x in vac):
        raise ValueError("vacuum must be 3 non-negative numbers (Å), or null "
                         "to clear it")
    return vac


def receipt_notice(level: str, message: str,
                   where: str = "cell.edit") -> Dict[str, str]:
    """One RECEIPT -- what an edit, a merge or a seam check just did -- as a
    wire notice, through :func:`_wire`; ``where`` defaults to ``cell.edit``.
    Receipts are not findings: they have no verdict, and nothing should key
    on an individual one.  A FINDING goes on the wire through :func:`_wire`
    itself (:func:`notices_for_report`, :func:`validate_periodicity`).
    """
    # BUILT THROUGH `issues.Issue`, and `about` is DERIVED (`_wire`).
    # Constructing an `Issue` first borrows its validated `severity`, so a
    # typo'd level raises HERE instead of reaching the browser as a notice
    # no stylesheet matches.
    return _wire(Issue(level, message, where))


def _refuse_on_error(s: Structure, lead: str = "") -> None:
    """Raise on the first error the ONE checker finds in ``s``'s box, in its
    sentence, after ``lead`` -- what the edit did that the sentence's box
    comes from.

    The edit door's half of § 8.2: the Cell page refuses the value you type,
    because its whole subject is that value and a good one entered straight
    after is accepted.  A structure that ARRIVED holding the same state is
    reported instead (``ok_structure_response``) -- same checker, two verdicts.
    """
    from .cell import resolve_and_check
    _rc, issues = resolve_and_check(s)
    _refuse_first_error(issues, lead)


def _refuse_first_error(issues, lead: str = "") -> None:
    """THE ONE REFUSAL of a box the one checker found nothing could be placed
    in: the first error-severity finding, in its sentence, after ``lead``."""
    for i in issues:
        if i.severity == "error":
            raise ValueError(lead + i.message)


def notices_for_report(issues, *, condition: bool = False
                       ) -> List[Dict[str, Any]]:
    """Findings as wire notices (:func:`_wire`), for a door that REPORTS
    rather than refuses -- the box's, a read's, a build's, a title's.
    ``condition``: the findings are the structure check's -- the box's or the
    geometry's -- so each row is marked one (``web/molview.md`` § 6.8); the
    door composing the answer knows where they came from, and says so here.

    **Error becomes warn here, deliberately.**  § 8.2: a request that is
    *loading or modifying* reports a bad box, with the structure, so the user
    can see the problem and fix it; only a request that is *generating
    something you would run* refuses.  The severity is not being softened --
    ``report(validate(...))`` still raises on the same finding at the emit
    door.  What changes is who is being answered.
    """
    return [_wire(replace(i, severity="warn") if i.severity == "error"
                  else i, condition=condition)
            for i in issues]


def _wire(i: "Issue", *, condition: bool = False) -> Dict[str, Any]:
    """One `Issue` as the wire notice the browser reads (`web/web-api.md`
    § 1): the finding's own wire object (`Issue.to_json`), ``about``, DERIVED
    from `where` so the two cannot drift -- `molview/ui.js` places notices by
    it (`n.about === subject`) -- and ``condition: true`` when the row is a
    condition of the structure, which an editable viewer draws and an
    action's line leaves to it (`validationFindings.withoutConditions`).  A
    condition is known by where the row came from, never by its id: a
    receipt carries a ``cell.`` id too (``cell.edit``).
    """
    return {**i.to_json(), "about": i.where.split(".")[0],
            **({"condition": True} if condition else {})}


def validate_periodicity(struct: Structure, engine: Optional[str] = None
                         ) -> Tuple[Structure, List[dict]]:
    """Check STORED periodicity against the § 6.1 table and REPORT.  Returns
    ``(struct, notices)``.

    THE ANSWER DOES NOT DEPEND ON HOW THE STATE ARRIVED: a stated origin is
    the structure's, warned about and never auto-fixed -- from disk and from
    the Cell page alike, which is the property the round-trip depends on.

    IT CORRECTS NOTHING, and must not.  Clause 1: `cell` / `engine_offset` hold
    only what the user set, and every resolved value is a VIEW that is never
    written back.  The struct comes out as it went in.

    The struct is still returned, and callers still adopt it, so that this stays
    the one seam every structure passes through rather than an optional check.

    Raises ``ValueError`` (the door maps it to HTTP 400) for a box with no
    volume or a periodic axis with no lattice -- a box nothing can be placed
    in.

    It asks the one checker, ``cell.resolve_and_check(struct)``, once, and
    hands the findings on -- the row-by-row reasoning is ``cell.check``'s,
    stated once, so this cannot disagree with the validator about the same
    box.
    """
    from .cell import resolve_and_check

    _rc, issues = resolve_and_check(struct)
    # ERRORS STILL RAISE HERE, because this door's callers are about to act
    # on the box -- a job emitted from it (`_shared.checked_periodicity`) --
    # and a state that cannot be computed in has to become an HTTP 400 rather
    # than a calculation (§ 8.2).  The LOADING doors report the same checker's
    # Issues instead, through the structure's own findings
    # (`validation.box_and_geometry`) -- one checker, two verdicts, exactly as
    # the contract says.
    _refuse_first_error(issues)
    # ...AND WHAT THE ENGINE HEARS, where one is named -- a calculation's
    # structure: an engine in free space is told only what binds every
    # engine (`cell.box_findings_for`, structure-periodicity.md § 2.1).
    if engine is not None:
        from .cell import box_findings_for
        issues = box_findings_for(engine, issues)
    return struct, [_wire(i, condition=True) for i in issues]


def _derived_box(s: Structure, what: str,
                 notices: List[dict]) -> Dict[str, Any]:
    """Shared § 6.2 v3 upstream-edit semantics: editing {vacuum,
    axis_kind} moves the box back to the DERIVED regime — explicit cell +
    origin cleared, boundary recomputed from the structure + vacuum: the
    box fields that clears, for the op's one write (``Structure.replace``),
    and its receipt said.

    Judges nothing.  A derived box with no volume -- a vacuum of 0 SET on a
    flat isolated axis (the typed value is never overridden), or a transport
    axis the structure has no length along, where vacuum does not apply --
    is the one checker's to refuse, on the result (``_refuse_on_error``), in
    the words the load reports and every deck refuses with.

    Says nothing about the default gap itself: it is a condition of the
    resulting box, which ``ok_structure_response`` reports for every
    hand-over rather than only for an edit -- a second producer here would
    deliver the same sentence twice."""
    if s.cell is not None or s.engine_offset is not None:
        notices.append(receipt_notice(
            "warn",
            f"{what} changed → the box is derived again: the "
            "explicit cell and any stated origin were reset, and the box is "
            "now the structure's size plus the per-direction vacuum, with "
            "the atoms centred in it."))
    # An assigned origin goes with the cell.
    return {"cell": None, "engine_offset": None}


def _apply_block(s: Structure, payload: Any,
                 notices: List[dict]) -> Structure:
    """Set § 6.2's whole cell at once -- the ``block`` op.

    THE CELL IS ONE FACT THAT TRAVELS TOGETHER (molview.md § 6.2), and the four
    single-field ops could only be spent one request at a time.  A panel that
    wanted to change two of them had to send two, which is not atomic: the
    second can be refused after the first has landed, leaving a box the user
    never asked for and a form that no longer describes it.  Worse, some pairs
    are unreachable in EITHER order -- turning an axis periodic needs the
    explicit cell already stored, and clearing that cell needs the axis already
    non-periodic -- so "become a periodic crystal" and "go back to a derived
    box" were two-step journeys through a state the gate refuses.

    So this one sets all four, and the box is checked ONCE, on the result.
    The intermediate states never exist, which is why the interlocks that make
    the step-at-a-time ops refuse are simply not in the way here -- the same
    rules are still enforced, on the result (``apply_edit``'s one check).
    """
    if not isinstance(payload, dict):
        raise ValueError(
            f"op 'block' takes the whole cell as an object with "
            f"{list(_BLOCK_KEYS)} -- a partial block is what this op exists to "
            f"replace")
    said = unknown_keys(payload, _BLOCK_KEYS)
    if said:
        raise ValueError(f"op 'block': {said}")

    kinds = _read_axis_kind(payload.get("axis_kind"))
    cell = _read_cell(payload.get("cell"))
    # THE PAIRING RULES, stated on the whole block rather than on the order
    # the fields arrived in: a periodic direction is a lattice, and there is
    # nothing to derive one from; an origin sits on a typed cell.
    if "periodic" in kinds and cell is None:
        raise ValueError(PERIODIC_NEEDS_A_CELL)
    corner = _read_corner(payload.get("box_corner"))
    if corner is not None and cell is None:
        raise ValueError(_ORIGIN_ON_A_TYPED_CELL)
    vac = _read_vacuum(payload.get("vacuum"))

    engine_offset = (None if cell is None or corner is None
                     else -np.asarray(corner, dtype=float))
    # WHOSE IT IS: a corner the panel sends back unchanged keeps its record --
    # the Cell page fills its origin boxes from the stated offset, whoever
    # stated it -- and only a new or moved corner is the person's.
    offset_by = (None if engine_offset is None
                 else s.offset_by if s.engine_offset is not None
                 and np.allclose(engine_offset, s.engine_offset,
                                 rtol=0.0, atol=1e-9)
                 else OFFSET_BY_PERSON)
    s = s.replace(cell=cell, engine_offset=engine_offset, offset_by=offset_by,
                  axis_kind=kinds, vacuum=None if vac is None else tuple(vac))

    # A RECEIPT: which regime the box is now in, because that is the fact the
    # panel's own switch is about and the one thing a user cannot read off the
    # numbers.
    if cell is None:
        notices.append(receipt_notice(
            "info",
            "the box is derived: the structure's extent plus the vacuum on "
            "each side, centred on the structure. Vacuum is authoritative."))
    else:
        where = ("its corner at the stated origin" if corner is not None
                 else "the atoms centred in it (Automatic)")
        notices.append(receipt_notice(
            "info",
            f"the box is the explicit cell, with {where}. Vacuum "
            f"values are reference-only from now on."))
    return s


def apply_edit(struct: Structure, op: str,
               payload: Any) -> Tuple[Structure, List[dict]]:
    """The § 6.2 v3 unified door: one entry point for the Cell-page edits.
    Returns (new struct, notices).  Raises ``ValueError`` on contract
    violations (the caller maps to HTTP 400).  Coordinates are NEVER
    touched here: the atoms are placed at emission (§ 6.0)."""
    if op not in OPS:
        raise ValueError(f"unknown periodicity op {op!r}; one of {OPS}")
    if struct.n_atoms == 0:
        raise ValueError(
            "no atoms loaded — load a structure before editing its box")
    notices: List[dict] = []
    s = _edit(struct, op, payload, notices)
    # ONE CHECK, ON THE RESULT, whatever the op: the box the person now has,
    # asked of the one checker -- the refusals the ops would raise about a
    # bad box are all its findings.  An edit that gave up a stated cell says
    # so first: the box the sentence measures is the one sized from the
    # atoms, not the cell on screen.
    _refuse_on_error(s, lead=(
        "This edit would clear the cell the structure states, sizing the box "
        "from the atoms instead. "
        if struct.cell is not None and s.cell is None else ""))
    # THE BOX MOVED, SO THE RECORD IS OUTDATED -- the same mark every
    # geometry op sets (`model/structure.md` § 2.2a) -- and only when it
    # moved: an Apply that changed nothing keeps the run's record, its
    # charge and spin among it (F12's review, G-D1: an unchanged block
    # marked the structure modified, and a later blank charge dropped the
    # recorded one).  Set on the result an edit that passed returns: one
    # that refuses raises before it, so a failed edit never carries it --
    # the rule `molview/model.js` states by marking inside its gate.  The
    # browser needs no mark of its own: `commitPeriodicityOp` POSTs to
    # `/api/structure/periodicity` and adopts the answer, so the flag
    # arrives from the one place that decides it.
    if not _same_box(struct, s):
        s.mark_contract_outdated()
    return s, notices


def _same_box(a: Structure, b: Structure) -> bool:
    """Whether ``a`` and ``b`` hold one box: the four facts the Cell page's
    block sets (:data:`_BLOCK_KEYS`) -- the cell, the stated origin
    (``engine_offset``), each axis's kind and the vacuum -- each number
    within the hand-off's own tolerance (`cell.PLACED_TOL_ANG`), which the
    page's rounding at the 6th decimal stays inside: a box the page shows
    and sends back is the box it was given."""
    from .cell import PLACED_TOL_ANG

    def close(x, y) -> bool:
        if x is None or y is None:
            return x is None and y is None
        return np.allclose(np.asarray(x, dtype=float),
                           np.asarray(y, dtype=float), rtol=0.0,
                           atol=PLACED_TOL_ANG)
    return (tuple(a.axis_kind) == tuple(b.axis_kind)
            and close(a.cell, b.cell)
            and close(a.engine_offset, b.engine_offset)
            and close(a.vacuum, b.vacuum))


def _edit(s: Structure, op: str, payload: Any,
          notices: List[dict]) -> Structure:
    """``op`` applied to ``s``: the copy it makes (``Structure.replace``,
    the box written once and checked by the one validator) returned, ``s``
    untouched -- its receipts added to ``notices``, its payload's own
    refusals raised; the box it leaves is judged by :func:`apply_edit`,
    once."""
    kinds = s.axis_kind

    if op == "block":
        return _apply_block(s, payload, notices)

    if op == "vacuum":
        # ``null`` CLEARS (molview.md § 9.5).
        v = _read_vacuum(payload)
        if "periodic" in kinds:
            raise ValueError(
                f"cannot re-derive the box while an axis is periodic: "
                f"{PERIODIC_NEEDS_A_CELL}. Make the axis isolated first, or "
                f"edit the cell explicitly")
        if v is None:
            # A RECEIPT, not an explanation: what the default now is, and what
            # it leaves between images, is a CONDITION of the resulting box,
            # and ``cell.check`` says it on this same response (the
            # door re-validates the result).
            notices.append(receipt_notice("info", "vacuum cleared."))
        return s.replace(vacuum=None if v is None else tuple(v),
                         **_derived_box(s, "vacuum", notices))

    if op == "axis_kind":
        new_kinds = _read_axis_kind(payload)
        if "periodic" in new_kinds:
            # Entering (or staying in) a periodic direction needs a real
            # lattice: keep an existing explicit cell (respected), else
            # refuse — there is nothing to derive one from.
            if s.cell is None:
                raise ValueError(f"{PERIODIC_NEEDS_A_CELL}. Set the cell "
                                 f"first, then the axis kind")
            s = s.replace(axis_kind=new_kinds)
            notices.append(receipt_notice(
                "info",
                "axis kinds updated; the existing explicit cell is kept "
                "(respected) and vacuum stays reference-only."))
            return s
        return s.replace(axis_kind=new_kinds,
                         **_derived_box(s, "periodicity", notices))

    if op == "cell":
        if payload is None:
            if "periodic" in kinds:
                raise ValueError(f"cannot clear the cell while an axis is "
                                 f"periodic: {PERIODIC_NEEDS_A_CELL}")
            # An assigned origin goes with the cell.
            s = s.replace(cell=None, engine_offset=None)
            notices.append(receipt_notice(
                "info",
                "explicit cell cleared; the box is derived again "
                "(structure size + 2·vacuum, molecule centred) and vacuum "
                "is authoritative."))
            return s
        # The cell is the person's: one the atoms do not fit, or a mirrored
        # one, is stored and said on the result (`cell.unfittable`,
        # `cell.left_handed`); only a box nothing can be placed in is refused
        # at the exit.  An origin the person assigned is kept: it is theirs,
        # and whether the atoms still fit is a CONDITION the door reports on
        # the result (molview.md § 6.8).
        s = s.replace(cell=_read_cell(payload))
        notices.append(receipt_notice(
            "info",
            ("explicit cell set; the stated origin is kept. "
             if s.engine_offset is not None else
             "explicit cell set; the atoms are centred in it (Automatic). ")
            + "Vacuum values are reference-only from now on."))
        return s

    # op == "box_corner" -- the person assigns the box's origin, or clears it
    # back to the rule (§ 6.0, *A stated offset*).  Automatic first: an
    # engine's stated 0 can sit on a box sized from the vacuum, and clearing
    # it needs no typed cell.
    if payload is None:
        s = s.replace(engine_offset=None)
        notices.append(receipt_notice(
            "info",
            "origin set back to Automatic: the atoms are centred in the cell"
            "."))
        return s
    if s.cell is None:
        raise ValueError(_ORIGIN_ON_A_TYPED_CELL)
    corner = _read_corner(payload)
    # The person's origin, kept by every door.
    s = s.replace(engine_offset=-np.asarray(corner, dtype=float),
                  offset_by=OFFSET_BY_PERSON)
    notices.append(receipt_notice(
        "info",
        f"origin set: the box's corner is at "
        f"{np.round(np.asarray(corner), 4).tolist()} Å, and the engine is "
        f"handed these coordinates minus it."))
    return s
