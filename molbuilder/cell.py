"""The one process line for the unit cell — resolve once, check once.

MODULE  cell (L1; imports ``structure``, ``issues`` and ``kmesh`` and nothing else)
ROLE    the ONE place a box is worked out, and the ONE place it is judged;
        and what each engine computes with -- the box, or free space
        (``engine_axis_kinds``, § 2.1)
USED-BY periodicity_gate (the hand-over gate + the edit door), validation/
        (the engine validators fold these in; ``validate`` asks which of
        the box's findings an engine hears), every emitter through
        ``to_engine`` (siesta/input.py, pyscf/input.py,
        pyscf/vibration_deck.py, transport/transiesta.py) and script_emit
        (the deck's ENGINE-OFFSET record), transport/compose.py + wizard.py,
        modify.py, trajectory_log/format.py, Structure.to_wire, and
        web/blueprints (_shared, modify); the engine's axes:
        electronic_state, validation/ (siesta, spectra), spectra/results
        (``computed_on``) and spectra/raman (``cut_estimate``), and
        pyscf/vibration_deck.py's view; the room along each lattice vector
        (``ResolvedCell.empty_span``): kmesh and transport/transiesta

Contract: docs/model/structure-periodicity.md § 6.0 (where the atoms sit) and
§ 6.1 / § 6.1a (what is true of the box), and the finding contract in
docs/science/validation.md § 4.1 (R1–R6).

WHY THIS MODULE EXISTS: one resolver, one checker, one vocabulary.  The box's
size is ``Structure``'s arithmetic; **where it sits is the engine offset**
(:func:`engine_offset`).  Nobody outside composes them: they compose here,
once, into a :class:`ResolvedCell`.  ``where`` is the stable id, as R1–R6
require.

WHAT IS NOT HERE, DELIBERATELY.

* **Engine checks.**  ``cell.vacuum_thin`` is SIESTA's advice,
  ``cell.periodic_in_gas_phase`` is PySCF's, ``cell.image_distance`` is a
  geometry measurement.  They already are Issues with a ``where`` and they
  already reach both surfaces; they stay in ``validation/`` where the engine
  knowledge is.  This module owns the facts that are true of a box regardless
  of what will be run on it -- and two engine facts the box needs beside
  them: whether the engine computes IN it at all (a molecule in free space
  does not), so which of those facts reach it (``box_findings_for``); and
  SIESTA's vacuum floors (``VACUUM_MIN_NEUTRAL_ANG``,
  ``VACUUM_MIN_CHARGED_ANG``), kept here so the box's notice of a defaulted
  vacuum says the number the validator judges by.
* **Receipts.**  "explicit cell cleared", "vacuum cleared" -- what an edit just
  DID.  A receipt is true for a moment and then meaningless, which is not what a
  finding is.  They stay on the gate, and the door returns them beside these.
* **Repair.**  Clause 1 forbids writing a resolved value back.  Nothing here
  mutates; ``resolve`` reads and ``check`` reports.
"""
from __future__ import annotations

import math as _math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .issues import Issue, ValidationError
from .kmesh import TRANSPORT_AXIS
from .structure import AXIS_KIND_TRANSPORT, Structure, atom_words

#: THE zero-volume threshold, in Å³.
#:
#: SIESTA builds reciprocal vectors from the cell and fails outright on a
#: singular one.  A real cell is 10²–10⁴ Å³, and even a deliberately tiny one
#: is ~1, so this only ever catches true degeneracy.
ZERO_VOLUME_TOL = 1e-6

#: THE VACUUM, PER SIDE (Å), AN ISOLATED MOLECULE WANTS so its periodic
#: images do not interact: basis orbitals reach 4-7 Å per atom with a DZP
#: basis and the inter-image gap is twice the vacuum, so the neutral floor
#: is set above the largest orbital radius; a charged system needs far more,
#: its image-charge Coulomb bias decaying only as 1/L (the Makov-Payne
#: notice).  The SIESTA validator judges by them (``cell.vacuum_thin``,
#: `validation.siesta`); here, below it, so the box's own notice of a
#: defaulted vacuum says the same number.
VACUUM_MIN_NEUTRAL_ANG = 8.0
VACUUM_MIN_CHARGED_ANG = 25.0


@dataclass(frozen=True)
class ResolvedCell:
    """Everything true about a structure's box, worked out ONCE.

    Consumers read fields.  Nobody re-derives, and nobody calls the
    ``Structure`` resolvers directly -- that is the whole point.

    ``box`` is ``None`` only when the box could not be worked out at all
    (``unresolvable`` then says why, and :func:`check` turns it into an
    error).  Everything else is always populated, so a caller never has to
    branch on absence to ask a simple question.  Where the box SITS is the
    engine offset's (:func:`engine_offset`), and a viewer's corner is
    ``Structure.to_wire``'s.
    """

    #: The 3×3 lattice the calculation will use, or None if unresolvable.
    box: Optional[np.ndarray]
    #: The per-side gap the box was actually built from -- what the user set,
    #: or the default where they set nothing.
    vacuum: Tuple[float, float, float]
    #: What the structure itself says: the typed triple, or None for "nobody
    #: chose one".  The pair (this, ``vacuum``) is what makes "(default)"
    #: answerable without a second opinion.
    stated_vacuum: Optional[Tuple[float, float, float]]
    axis_kind: Tuple[str, str, str]
    #: "manual" when an explicit cell decides the box (vacuum is then
    #: reference-only), "derived" when the molecule + vacuum + kinds do.
    regime: str
    #: Axes whose gap is the default because no vacuum was set.
    defaulted_axes: Tuple[int, ...]
    #: |det(box)|, in Å³.  0.0 when unresolvable.
    volume: float
    #: True when every atom sits inside the box along every NON-periodic axis.
    #: Along a periodic axis, atoms outside are legitimate images, so they are
    #: never counted against containment (§ 2).
    contains_atoms: bool
    #: Set when the box could not be worked out; the reason, in the user's
    #: words.  :func:`check` promotes it to an error Issue.
    unresolvable: Optional[str] = None
    #: det(box) > 0.  A left-handed (mirrored) cell is said, never refused:
    #: SIESTA takes the volume's absolute value (volcel.f) and divides by the
    #: signed triple product for its reciprocal vectors (reclat.f).
    right_handed: bool = True
    #: Non-periodic axes whose FRACTIONAL extent exceeds 1 — the structure
    #: cannot fit along them for ANY origin, so moving the corner cannot help.
    #: Distinct from ``contains_atoms``, which is about the corner it HAS.
    unfittable_axes: Tuple[int, ...] = ()
    #: Per-axis (near, far) gap in Å between the structure and the box faces.
    #: Negative means atoms poke out of that face.  Empty without a box.
    clearances: Tuple[Tuple[float, float], ...] = ()
    #: PERIODIC axes the atoms' span is longer than, so some lie past a face
    #: for any origin: legal -- an image the engine wraps, a crystal written
    #: with whole molecules -- and warned (§ 6.0, check 1).
    beyond_periodic_axes: Tuple[int, ...] = ()
    #: PERIODIC axes the span fits along with atoms past a face once placed,
    #: each with those atoms (0-based, in the user order, as
    #: ``outside_atoms``): the rule centres a span that fits, so there the
    #: ORIGIN the structure states put them past (§ 6.0, *A stated offset*),
    #: whatever frame the coordinates are in.
    origin_past_periodic_atoms: Tuple[Tuple[int, Tuple[int, ...]], ...] = ()
    #: NON-periodic axes with atoms outside the box, each with those atoms
    #: (0-based, in the user order -- ``Structure.map_to_user_index``) -- what
    #: ``contains_atoms`` is False about, named so a person can say which
    #: (plan § 5q D12; `model/overview.md` § 2.2a).
    outside_atoms: Tuple[Tuple[int, Tuple[int, ...]], ...] = ()

    @property
    def empty_span(self) -> Tuple[float, ...]:
        """Per lattice vector, the length in Å the atoms leave empty: the
        near and far clearances together, never below 0 -- the room between
        the structure and its next image along that vector, wherever the
        corner sits.  Empty without a box."""
        return tuple(max(0.0, near + far) for near, far in self.clearances)

    @property
    def has_volume(self) -> bool:
        return self.volume > ZERO_VOLUME_TOL

    @property
    def is_manual(self) -> bool:
        return self.regime == "manual"


def resolve(struct: Structure, *,
            box: Optional[np.ndarray] = None) -> ResolvedCell:
    """Work the box out, once, and say everything that is true of it.

    ``box`` overrides what the structure resolves to -- for a caller judging
    the box it will write (``validate``'s ``cell``).  The checker must judge
    the box that will ACTUALLY be used, or it is answering about a box nobody
    will run.  Omitting it is the normal case and asks the structure.

    Never raises for a *structure* problem: a periodic axis with no lattice is
    a legitimate thing to have loaded and be about to fix, so it comes back as
    ``unresolvable`` rather than an exception.  That is what lets one code path
    serve both "refuse to generate" and "open it so it can be corrected"
    (§ 8.2's two verdicts) instead of the caller catching exceptions to tell
    them apart.
    """
    kinds = tuple(struct.axis_kind)
    stated = (tuple(float(v) for v in struct.vacuum)
              if struct.vacuum is not None else None)
    eff = struct.effective_vacuum()
    regime = "manual" if struct.cell is not None else "derived"
    defaulted = tuple(struct.defaulted_vacuum_axes())

    # NOTE the regime is NOT touched by ``box``.  A box handed in changes WHICH
    # box is measured; it says nothing about whether the USER typed a cell.
    common = dict(
        vacuum=eff,
        stated_vacuum=stated,
        axis_kind=kinds,                       # type: ignore[arg-type]
        regime=regime,
        defaulted_axes=defaulted,
    )

    if struct.n_atoms == 0:
        # Nothing to wrap.  Not an error -- a blank viewer is a legal state --
        # so it resolves to "no box" and every check stays quiet.
        return ResolvedCell(box=None, volume=0.0, contains_atoms=True,
                            **common)

    if box is not None:
        box = np.asarray(box, dtype=float).reshape(3, 3)
    try:
        if box is None:
            box = np.asarray(struct.resolve_cell(), dtype=float)
    except ValueError as exc:
        # The one structural impossibility ``resolve_cell`` raises for: a
        # `periodic` axis with no explicit lattice.  A bounding box is not a
        # lattice, and one can never be invented from coordinates (§ 3).
        return ResolvedCell(box=None, volume=0.0, contains_atoms=True,
                            unresolvable=str(exc), **common)

    # WHERE THE BOX SITS: at -engine_offset of these coordinates -- the offset
    # the structure states, or the rule's (§ 6.0).  A singular box places
    # nothing; `cell.no_volume` says so, and the corner is the origin's.
    try:
        corner = -engine_offset(struct, box=box)
    except ValueError:
        corner = np.zeros(3, dtype=float)

    # ONE fractional projection, from the corner this box has.  Containment,
    # the span that decides fit (no corner changes it) and the clearances all
    # derive from it, and the determinant is taken once.
    frac = _fractional(struct, box, corner)
    det = float(np.linalg.det(box))
    outside = _outside(frac, box)
    longer = _longer_than_cell(frac, box)
    return ResolvedCell(
        box=box,
        volume=abs(det),
        # A singular box fits nothing: no projection, so nothing is inside.
        contains_atoms=frac is not None and not any(
            kinds[i] != "periodic" for i in outside),
        right_handed=det > 0.0,
        unfittable_axes=tuple(i for i in longer if kinds[i] != "periodic"),
        clearances=_clearances(frac, box),
        beyond_periodic_axes=tuple(i for i in longer
                                   if kinds[i] == "periodic"),
        origin_past_periodic_atoms=tuple(
            (i, tuple(struct.map_to_user_index(atoms)))
            for i, atoms in sorted(outside.items())
            if kinds[i] == "periodic" and i not in longer),
        outside_atoms=tuple((i, tuple(struct.map_to_user_index(atoms)))
                            for i, atoms in sorted(outside.items())
                            if kinds[i] != "periodic"),
        **common,
    )


def _fractional(struct: Structure, box: np.ndarray,
                origin: np.ndarray) -> Optional[np.ndarray]:
    """Atom positions in fractions of the box, measured from ``origin``.

    Triclinic-safe: solves ``boxᵀ · frac = pos − origin`` rather than dividing
    by row norms, which would be wrong the moment a lattice vector is not
    axis-aligned.  ``None`` when the box is singular and nothing can be solved.
    """
    if struct.n_atoms == 0:
        return None
    try:
        rel = struct.positions.astype(float) - np.asarray(
            origin, dtype=float).reshape(1, 3)
        return np.linalg.solve(box.T, rel.T).T
    except np.linalg.LinAlgError:
        return None


def _tolerances(box: np.ndarray) -> np.ndarray:
    """The containment tolerance per lattice vector, as a FRACTION of it:
    :data:`PLACED_TOL_ANG` Å, a distance (:func:`_outside` says why)."""
    lens = np.linalg.norm(box, axis=1)
    return np.where(lens > 0.0, PLACED_TOL_ANG / np.where(lens > 0.0, lens, 1.0),
                    0.0)


def _outside(frac: Optional[np.ndarray],
             box: np.ndarray) -> Dict[int, List[int]]:
    """Lattice vector -> the atoms past one of its faces (0-based), to
    :data:`PLACED_TOL_ANG` Å -- the ONE answer the box's containment and its
    periodic-face warning read.  The tolerance is a DISTANCE, never a
    fraction: TranSIESTA stopped on an atom 1.6e-5 Å outside (2026-09-25),
    and a fractional 1e-6 is 3.7e-5 Å on a 37 Å cell.

    The caller splits it by axis kind: along a NON-periodic axis an atom
    outside is outside the box; along a periodic one it is an image the engine
    wraps -- legal, and worth saying (§ 6.0, check 1) -- and requiring
    containment there is what made real crystals unopenable (§ 2).  ``{}``
    for a singular box, which has no projection to judge.
    """
    if frac is None:
        return {}
    tol = _tolerances(box)
    out: Dict[int, List[int]] = {}
    for i in range(3):
        bad = np.where((frac[:, i] < -tol[i]) | (frac[:, i] > 1.0 + tol[i]))[0]
        if len(bad):
            out[i] = [int(k) for k in bad]
    return out


def _transiesta_stops(axes, kinds: Sequence[str]) -> str:
    """TranSIESTA's own stop, said where it can apply -- atoms outside the
    cell along the transport axis (§ 6.0, check 2) -- as a sentence after a
    note's own, else ``""``.  What it stops on is its own rule
    (`m_ts_options.F90`): a lead atom outside, and a device atom under a
    bias; a buffer atom may lie anywhere."""
    if not any(kinds[i] == AXIS_KIND_TRANSPORT for i in axes):
        return ""
    return (" TranSIESTA stops when a lead atom lies outside its cell along "
            "the transport direction, and when a device atom does under a "
            "bias.")


#: What a finding of atoms an origin left outside or past a face says of it
#: -- the one sentence both findings carry: the cell's origin is fixed, and
#: every calculation keeps it (§ 6.0, *A stated offset*, *Every stated origin
#: is kept*; who fixed it does not matter -- the user, 2026-12-10: "it is
#: about the fact: automatic or explicitly set").
_ORIGIN_KEPT = ("The cell's origin is fixed, and every calculation keeps it: "
                "nothing moves the atoms for you.")


def _name_outside(bad, kinds: Sequence[str]) -> str:
    """``{axis: atoms}`` in words -- "a (isolated): atom index 2; c
    (transport): atom indices 0, 1", each atom by its index in the user order
    (`structure.atom_words`)."""
    return "; ".join(
        f"{'abc'[i]} ({kinds[i]}): {atom_words(list(atoms), limit=8)}"
        for i, atoms in sorted(dict(bad).items()))


def _longer_than_cell(frac: Optional[np.ndarray],
                      box: np.ndarray) -> Tuple[int, ...]:
    """Lattice vectors the structure cannot fit along for ANY origin.

    The distinction from containment is the actionable one: a contained-ness
    failure is fixed by moving the corner, this one cannot be — the cell is
    simply too short along that axis.  Along a non-periodic axis it is
    ``cell.unfittable``; along a periodic one, a crystal written with whole
    molecules, crossing its faces whatever the origin.

    Measured on the SPAN of the fractional coordinates, which no choice of
    origin changes -- so the caller passes the projection it already made
    rather than this making a second one.
    """
    if frac is None:
        return ()
    tol = _tolerances(box)
    return tuple(
        i for i in range(3)
        if float(frac[:, i].max() - frac[:, i].min()) > 1.0 + 2 * tol[i]
    )


def _clearances(frac: Optional[np.ndarray],
                box: np.ndarray) -> Tuple[Tuple[float, float], ...]:
    """Per-axis (near, far) gap in Å between the structure and the box faces."""
    if frac is None:
        return ()
    lens = np.linalg.norm(box, axis=1)
    return tuple(
        (float(frac[:, i].min() * lens[i]),
         float((1.0 - frac[:, i].max()) * lens[i]))
        for i in range(3)
    )


def _no_volume_words(rc: ResolvedCell) -> str:
    """The one sentence a box with no volume is refused in -- at the edit and
    at every deck, and reported on a load: which side is flat, and the way
    out that side takes.  A stated cell's is a row to give a length.  A box
    sized from the atoms is flat along an isolated axis only where the
    vacuum set there is ~0 (§ 6.1's default gap is never 0), and along a
    transport axis wherever the structure is: vacuum does not apply there,
    so its way out is a stated cell or another kind (§ 6.1a, table A)."""
    lengths = np.linalg.norm(rc.box, axis=1)
    # A FLAT SIDE is one shorter than the cube root of the volume tolerance:
    # a box whose rows are at right angles -- every box sized from the atoms
    # -- has a volume below the tolerance only with such a side, so the
    # sentence always names one there.  A stated cell with none is three
    # rows in one plane.
    flat = [i for i in range(3) if lengths[i] < ZERO_VOLUME_TOL ** (1 / 3)]
    head = (f"This box is flat ({' × '.join(f'{v:g}' for v in lengths)} Å), "
            f"so there is no space for the calculation to happen in. ")
    if not flat:
        why = ("No one side is without length: the three vectors lie in one "
               "plane. Make them point in three directions.")
    elif rc.is_manual:
        names = ", ".join("abc"[i] for i in flat)
        why = (f"The cell this structure states has no length along {names}. "
               f"Give {'that row' if len(flat) == 1 else 'those rows'} a "
               f"real length.")
    else:
        why = " ".join(
            f"Along {'abc'[i]}, a transport axis, the structure has no "
            f"length, and vacuum does not apply there: the box is only as "
            f"long as the structure. State a cell for that direction, or "
            f"change the axis's kind."
            if rc.axis_kind[i] == AXIS_KIND_TRANSPORT else
            f"Along {'abc'[i]}, the structure is flat and the vacuum set "
            f"there is {rc.vacuum[i]:g} Å. Set a larger vacuum there."
            for i in flat)
    return head + why + " Nothing you set has been changed."


# --------------------------------------------------------------------- #
#  The one checker                                                      #
# --------------------------------------------------------------------- #

def check(rc: ResolvedCell) -> List[Issue]:
    """Every fact that is true of a box, whatever will be run on it.

    Severity is the whole verdict mechanism: ``report(issues)`` raises on
    `error`, so a generating door refuses and a loading door -- which calls
    ``report(..., raise_on_error=False)`` or simply passes the list on --
    reports.  Neither decides for itself what a bad box costs (§ 8.2).
    """
    out: List[Issue] = []

    if rc.unresolvable:
        out.append(Issue("error", rc.unresolvable, "cell.unresolvable"))
        return out                              # nothing else can be said

    if rc.box is None:
        return out                              # empty structure: no box, no facts

    # ``has_volume`` first: a degenerate box has det == 0, which is not
    # "left-handed" -- it is the no-volume finding below, and reporting both
    # would give one cause two names.  Left-handed means genuinely MIRRORED
    # (det < 0): SAID, NEVER REFUSED (the user, 2026-12-04: "they're all
    # advisory") -- SIESTA takes the volume's absolute value (volcel.f) and
    # runs it.  The fractional projection is the box's whatever its
    # handedness, so everything below is asked of it as of any other.
    if not rc.right_handed and rc.has_volume:
        det = float(np.linalg.det(rc.box))
        out.append(Issue(
            "warn",
            f"This cell is mirrored: its three vectors turn the wrong way "
            f"round (left-handed, det = {det:.6g}). SIESTA runs it as given. "
            f"If it is not meant, swap any two of the three rows, or flip "
            f"the sign of one.",
            "cell.left_handed"))

    # SAID, NEVER REFUSED (§ 6.0, check 1): along a direction that does not
    # repeat, the molecule then meets its own image -- SIESTA computes it as
    # set; TranSIESTA's own stop is said where the axis is the transport one.
    if rc.unfittable_axes:
        names = ", ".join("abc"[i] for i in rc.unfittable_axes)
        out.append(Issue(
            "warn",
            f"The molecule is longer than the cell along {names}, so no "
            f"placement fits it inside: there it meets its own periodic "
            f"image.{_transiesta_stops(rc.unfittable_axes, rc.axis_kind)} "
            f"Make the cell longer along {names}, or clear the cell and let "
            f"the box be sized around the molecule.",
            "cell.unfittable"))

    if not rc.has_volume:
        out.append(Issue("error", _no_volume_words(rc), "cell.no_volume"))

    # YOUR VACUUM IS DOING NOTHING -- said whenever it is true, which is the
    # point.  A condition, not a receipt: it is true until
    # the regime changes, so it belongs here and is answered on every
    # hand-over, whatever else the box has wrong with it.
    #
    # Silent when no vacuum was set: there is no expectation to correct.
    #
    # ALSO SILENT WHEN THE STORED VACUUM IS ALL ZEROS.  A zero vacuum being
    # ignored changes nothing about the box, so the sentence is true and
    # useless -- it corrects an expectation nobody has.  What earns the interruption is a
    # NUMBER THE USER CHOSE that has stopped counting.
    if (rc.is_manual and rc.stated_vacuum is not None
            and any(float(v) != 0.0 for v in rc.stated_vacuum)):
        typed = ", ".join(f"{v:g}" for v in rc.stated_vacuum)
        # THE WHOLE TRUTH: the typed cell takes over the box, and the engine
        # offset places the atoms in it, so a vacuum decides nothing at all.
        out.append(Issue(
            "info",
            f"Your vacuum ({typed} Å) is not setting the box, because you "
            f"typed a cell and that cell is the box. To have it size the box "
            f"again, clear the cell.",
            "cell.vacuum_ignored"))

    # ONLY IN THE DERIVED REGIME.  Under an explicit cell the vacuum is
    # reference-only (§ 6.2), so announcing a default gap would describe a
    # number that never reaches the calculation -- a molecule in a hand-typed
    # 30 Å box would be told the box came from a 3 Å default.  Same trap as
    # ``cell.vacuum_thin``.
    if rc.defaulted_axes and not rc.is_manual:
        gap = rc.vacuum[rc.defaulted_axes[0]]
        where = ", ".join("abc"[i] for i in rc.defaulted_axes)
        plural = "axes" if len(rc.defaulted_axes) > 1 else "axis"
        out.append(Issue(
            "info",
            f"No vacuum set, so {plural} {where} got the default {gap:g} Å on "
            f"each side — leaving {2 * gap:g} Å between your molecule and the "
            f"next copy of it. That is enough to make a valid box, but usually "
            f"too little for an accurate result: {VACUUM_MIN_NEUTRAL_ANG:g} Å "
            f"per side or more is typical. Set a vacuum to choose your own.",
            "cell.vacuum_defaulted"))

    # ONE CAUSE, ONE FINDING.  A box with no volume fails containment by
    # construction -- nothing fits in nothing -- so reporting both would hand
    # the user two problems to chase where there is one to fix.  The volume is
    # the cause; containment is its shadow.
    # ``unfittable`` already says the cell is too short along its axes, and
    # says it better -- it names them and rules out moving the corner.
    # Repeating it there as a containment warning would be the same defect
    # twice; the axes it does not cover are said here.
    #
    # With the rule placing the atoms, an atom outside along a non-periodic
    # axis IS an unfittable axis -- centring leaves one outside only when the
    # span is wider than the cell -- so what is left to say here is the STATED
    # offset's: an origin that no longer wraps the atoms.  Said wherever the
    # box is -- the edit, the report of every deck whose engine computes in
    # the cell -- and nothing refuses it (§ 6.0, check 1).
    rest = tuple((i, atoms) for i, atoms in rc.outside_atoms
                 if i not in rc.unfittable_axes)
    if rest and rc.has_volume:
        gaps = ", ".join(f"{'abc'[i]} {n:.2f}/{f:.2f}"
                         for i, (n, f) in enumerate(rc.clearances))
        out.append(Issue(
            "warn",
            f"Some atoms are outside the box -- "
            f"{_name_outside(rest, rc.axis_kind)}. "
            f"Room to spare at each end, in "
            f"Å — a negative number means atoms stick out that side: {gaps}. "
            f"{_ORIGIN_KEPT}"
            f"{_transiesta_stops([i for i, _ in rest], rc.axis_kind)}"
            f" Move the origin, or set it back to Automatic, or make the cell "
            f"bigger.",
            "cell.atoms_outside"))

    # PAST A PERIODIC FACE: legal -- an image the engine wraps -- and said,
    # now that every engine is handed placed coordinates (user, 2026-09-25:
    # "we should now give warning/error when atoms are outside boundary for
    # all cases").  Two causes, two findings.  Where the atoms would fit, the
    # origin put them there: the atoms named and the origin said, its way on
    # Automatic (the user, 2026-12-09: "i set a manual origin when i selected
    # the corner atom ... i thought the run would correct it").
    if rc.origin_past_periodic_atoms and rc.has_volume:
        out.append(Issue(
            "warn",
            f"Some atoms lie past a face of the cell where it is periodic -- "
            f"{_name_outside(rc.origin_past_periodic_atoms, rc.axis_kind)}: "
            f"the engine treats them as images of atoms inside it. "
            f"{_ORIGIN_KEPT} If they are not meant to cross, set it back to "
            f"Automatic: the structure's centre is then aligned with the "
            f"cell's centre.",
            "cell.origin_past_periodic_face"))
    # Where the span is longer than the cell, no origin fits it: a crystal
    # written with whole molecules is the case.
    if rc.beyond_periodic_axes and rc.has_volume:
        out.append(Issue(
            "warn",
            f"Some atoms lie past a face of the cell along "
            f"{', '.join('abc'[i] for i in rc.beyond_periodic_axes)}, which "
            f"is periodic: the engine treats them as images of atoms inside "
            f"it. That is legal -- a crystal written with whole molecules "
            f"crosses its faces -- but check it is what you meant.",
            "cell.beyond_periodic_face"))

    return out


def resolve_and_check(struct: Structure
                      ) -> Tuple[ResolvedCell, List[Issue]]:
    """The whole line in one call — what almost every caller wants."""
    rc = resolve(struct)
    return rc, check(rc)


#: The box's findings that atoms lie outside it or past a face -- what the
#: check "every atom is inside the cell" answers (§ 7: the Cell op-tab's line
#: and the save's reminder read it off the structure, `Structure.to_wire`).
OUTSIDE_FINDINGS = ("cell.atoms_outside", "cell.origin_past_periodic_face",
                    "cell.beyond_periodic_face", "cell.unfittable")


def outside_said(struct: Structure) -> List[Issue]:
    """The box's own findings that atoms of ``struct``, as it stands, lie
    outside the cell or past a face (:data:`OUTSIDE_FINDINGS`) -- empty when
    every atom is inside (§ 6.0, check 1).  The structure's own kinds: no
    engine is asked."""
    return [i for i in check(resolve(struct)) if i.where in OUTSIDE_FINDINGS]


# --------------------------------------------------------------------- #
#  The engine offset -- ONE placement rule, for every engine            #
#                                                                       #
#  Contract: docs/model/structure-periodicity.md § 6.0.  Every engine   #
#  is handed the design coordinates plus ``engine_offset`` with the     #
#  cell's corner at (0,0,0); a reader of an engine's own output states  #
#  the offset as zero.  Nothing else translates atoms.                  #
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class EngineFrame:
    """The coordinates an engine is handed, and the one number that put them
    there.

    ``positions`` are in the engine's frame -- the cell's corner at (0,0,0).
    ``applied_offset`` is the correction ADDED to the coordinates this frame
    was made from (:func:`to_engine`): the rule's answer for design
    coordinates, or the offset the structure states -- zero for coordinates
    that already are an engine's.  The invariant is coordinates + offset:
    ``source + applied_offset == positions``, and the positions themselves
    carry no offset -- :func:`require_placed` checks exactly that.
    """

    #: 3×3, rows are the lattice vectors, Å.
    cell: np.ndarray
    #: n×3, Å, in the engine's frame.
    positions: np.ndarray
    #: 3, Å.
    applied_offset: np.ndarray
    #: True when the offset was the structure's own STATED one -- an origin
    #: the person assigned, or an engine's output (0) -- rather than the
    #: rule's.  A stated offset need not centre the atoms, so the hand-off
    #: gate asks nothing of it (:func:`require_placed`); what it leaves
    #: outside a face is the box's to say (:func:`check`).
    stated: bool = False


def _lattice(struct: Structure, box: Optional[np.ndarray]) -> np.ndarray:
    """The cell the atoms are placed in: ``box`` when a generator passes one,
    else the structure's resolved cell."""
    raw = box if box is not None else struct.resolve_cell()
    if raw is None:
        raise ValueError("there is no cell to place the atoms in: the "
                         "structure is empty and states none")
    return np.asarray(raw, dtype=float).reshape(3, 3)


def engine_offset(struct: Structure, *,
                  box: Optional[np.ndarray] = None) -> np.ndarray:
    """THE placement rule: the rigid translation that centres the atoms' span
    -- as authored, never re-wrapped -- inside the cell along each lattice
    vector.

    **Fractional**, because on a skewed cell a Cartesian bounding box is wider
    than the lattice vector it lies along -- the junction that surfaced this
    (2026-09-25) spans 10.093 Å in x against |a| = 8.651 Å -- and cannot say
    what "centred" means.  **Never re-wrapped**, because the widest gap along
    an axis need not be the seam: that junction's Au–S contacts (2.399 Å) are
    wider than its seam (2.355 Å), so cutting at the widest gap would put the
    molecule on the cell face.  Translating the atoms as authored keeps a
    device whole.

    Computed from the cell and every atom's position and from nothing else --
    no axis kind, no vacuum, no label -- UNLESS THE STRUCTURE STATES ONE
    (§ 6.0, *A stated offset*): an origin the person assigned, or the ``0`` of
    coordinates that came from an engine.  That is returned as it stands; the
    rule is the default, not a cage.  ``box`` overrides the resolved cell, as
    in :func:`resolve`.
    """
    if struct.engine_offset is not None:
        return np.asarray(struct.engine_offset, dtype=float).copy()
    if struct.n_atoms == 0:
        return np.zeros(3)
    return _centring(_lattice(struct, box), struct.positions.astype(float))


def _centring(lattice: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """The rule on raw arrays: the translation centring the fractional span of
    ``positions`` along each row of ``lattice``."""
    if len(positions) == 0:
        return np.zeros(3)
    try:
        frac = np.linalg.solve(lattice.T, positions.T).T
    except np.linalg.LinAlgError:
        raise ValueError("the cell is singular, so no atom can be placed in "
                         "it -- a lattice needs three independent vectors")
    lo, hi = frac.min(axis=0), frac.max(axis=0)
    return (0.5 - (lo + hi) / 2.0) @ lattice


#: How far from zero the offset left on handed-off coordinates may be, in Å:
#: float round-off only.  A real miss is the size of a vacuum gap.
PLACED_TOL_ANG = 1e-6


def require_placed(frame: "EngineFrame") -> None:
    """At the hand-off the cell origin is (0,0,0) and the atoms are where the
    rule placed them -- the correction applied (user, 2026-09-25: *"the siesta
    receives a cell origin at 0,0,0 always as it expects with all coordinates
    corrected"*).  Raises ``ValueError`` when a COMPUTED frame whose atoms are
    not centred reached the engine without :func:`to_engine`, the one door:
    molbuilder's own placement, a bug in an emitter, and it should look like
    one.  What a placement leaves outside a face -- a stated origin, a cell
    shorter than the atoms -- is the box's to say (:func:`check`; § 6.0,
    check 1), in the report of every deck whose engine computes in the cell,
    and the deck is written as set.
    """
    if not frame.stated:
        left = _centring(frame.cell, frame.positions)
        if float(np.linalg.norm(left)) > PLACED_TOL_ANG:
            raise ValueError(
                "the atoms handed to the engine still carry an offset of "
                + str(tuple(round(float(v), 6) for v in left))
                + " Å: they were not placed by cell.to_engine"
                ", so the engine would "
                "see them where nobody put them")


def to_engine(struct: Structure, *,
              box: Optional[np.ndarray] = None) -> EngineFrame:
    """What every engine is handed: the design coordinates plus
    :func:`engine_offset`, the cell's corner at (0,0,0).

    The one door an emitter takes.  The design coordinates are the author's
    intent and are never changed: this returns new positions and leaves
    ``struct`` alone.

    A box nothing can be placed in -- a periodic axis with no lattice, or a
    singular lattice -- is refused with the one checker's own finding
    (``cell.unresolvable`` / ``cell.no_volume``), because a spec builder places
    the atoms before the settings gate runs, and every prep door answers a
    finding with its sentence (`workflow.md` § 9)."""
    try:
        lattice = _lattice(struct, box)
        offset = engine_offset(struct, box=lattice)
    except ValueError as exc:
        found = [i for i in check(resolve(struct, box=box))
                 if i.severity == "error"]
        if not found:
            raise
        raise ValidationError(found) from exc
    return EngineFrame(cell=lattice,
                       positions=struct.positions.astype(float) + offset,
                       applied_offset=offset,
                       stated=struct.engine_offset is not None)


# --------------------------------------------------------------------- #
#  What the engine computes with -- the structure's kinds, or a         #
#  cluster's                                                            #
#                                                                       #
#  Contract: docs/model/structure-periodicity.md § 2.1 (plan § 5w K8).  #
# --------------------------------------------------------------------- #

_CLUSTER = ("isolated", "isolated", "isolated")


def engine_axis_kinds(engine: str, struct: Structure) -> Tuple[str, str, str]:
    """The axis kinds ``engine`` computes ``struct`` on -- the one door every
    question about the CALCULATION asks, rather than the structure's own field
    (§ 2.1): a cluster's on an engine that computes one molecule in free
    space (:func:`computes_in_cell`), else the structure's.  The structure
    keeps its kinds either way."""
    if not computes_in_cell(engine):
        return _CLUSTER
    return tuple(struct.axis_kind)


def computes_a_molecule(engine: str, struct: Structure) -> bool:
    """Whether ``engine`` computes ``struct`` as a molecule -- every axis it
    computes on isolated (:func:`engine_axis_kinds`): the electronic state's
    *finite* (`electronic_state`), a result's modes computed with no box
    (`spectra.results.computed_on`), and what a Raman view's lower cuts are
    read against a gap for (`spectra.raman.cut_estimate`;
    `engines/vibration.md` § 5.12)."""
    return all(k == "isolated" for k in engine_axis_kinds(engine, struct))


def computes_in_cell(engine: str) -> bool:
    """Whether ``engine`` computes in the structure's cell -- its record's
    word (`engine_table`, ``computes_in``).  An engine that builds the atoms
    as ONE MOLECULE in free space, whatever the cell -- PySCF's ``gto.M`` is
    gas phase -- computes a cluster: its electron count a molecule's, a
    vibration removing a free cluster's motions, no box to judge; its box
    only places the atoms (§ 6.0)."""
    from .engine_table import engine as _engine, engines
    return not (engine in engines() and _engine(engine).free_space)


def box_findings_for(engine: str, findings: Sequence[Issue]) -> List[Issue]:
    """Which of the box's findings (:func:`check`) ``engine`` hears (§ 2.1,
    § 6.1a table B).  An engine that computes in the cell hears all of them.
    One in free space hears the box's refusals alone -- a box nothing can be
    placed in, and every engine's atoms are placed in the box; the rest is
    advice about a calculation in the box."""
    if computes_in_cell(engine):
        return list(findings)
    return [i for i in findings if i.severity == "error"]


# --------------------------------------------------------------------- #
#  A layered slab's own periodic repeat                                 #
#                                                                       #
#  Contract: docs/science/junction-cell.md § 5.  One caller --          #
#  transport.wizard.extract_electrode_model, the bulk-lead cell         #
#  TranSIESTA needs.  It lives here, below the engine, because the      #
#  repeat of a layered box is a fact about the box.                     #
# --------------------------------------------------------------------- #

#: Two atoms whose z differ by less than this are the same atomic layer.
#: 0.5 Å is well below any real interlayer spacing (Au(111) ≈ 2.35 Å)
#: and well above relaxation jitter within a layer.
LAYER_TOL_ANG = 0.5


def detect_layers(z, tol_ang: float = LAYER_TOL_ANG) -> List[float]:
    """Cluster z-coordinates into atomic layers; return sorted layer
    centroids (low → high).

    Single-linkage along the sorted z axis: a new layer starts whenever
    the gap to the previous atom exceeds ``tol_ang``.  Returns the mean
    z of each cluster.
    """
    zs = np.sort(np.asarray(z, dtype=float))
    if zs.size == 0:
        return []
    layers: List[List[float]] = [[float(zs[0])]]
    for val in zs[1:]:
        if float(val) - layers[-1][-1] > tol_ang:
            layers.append([float(val)])
        else:
            layers[-1].append(float(val))
    return [float(np.mean(layer)) for layer in layers]


#: How far two adjacent-layer spacings in one lead may differ before it is
#: said not to be a bulk lead (:func:`uneven_layers`).
#:
#: A frozen lead's spacings are equal by construction: `modify.add_slab`
#: gives every atom in a layer the SAME z, and measuring an Au(111)
#: 2x2x4 slab shows it -- within-layer spread 0.0, and the three
#: spacings agreeing to 4e-16.  The builder contributes nothing; `add_slab`
#: picks its layers by this same rule (:func:`detect_layers`).
#:
#: So this is the noise floor of the FILE ROUND TRIP and nothing else,
#: DERIVED FROM THE WRITER rather than from any file on disk: a lead
#: arrives as a `.xyz` + sidecar pair, and `to_xyz` writes `%12.6f`.
#: Per-atom rounding <= 5e-7 A, and a spread is a difference of
#: differences of layer means, so <= 4x that = 2e-6 A.  1e-3 leaves
#: ~500x headroom over that and sits ~50x below the smallest defect
#: worth saying, a surface layer relaxed by ~0.05 A (1-3% of
#: Au(111)'s 2.35).
#:
#: NOT interchangeable with `transport.wizard.FROZEN_TOL_ANG` despite the
#: equal value: that one is a budget PER ATOM, this one is on the spread.
UNIFORM_SPACING_TOL_ANG = 1e-3


def bulk_z_period(
    layer_z: Sequence[float],
    outer: int = 0,
) -> Tuple[float, float, int]:
    """The bulk repeat of a lead, from its layer centroids.

    Returns ``(z_period, d_interlayer, n_layers)``.  ``d_interlayer`` is
    the spacing at the lead's outer end -- ``outer`` 0 the lowest pair of
    layers, -1 the highest: the end farthest from the rest of the
    junction, the bulk side -- and ``z_period = z_span + d_interlayer``,
    so the next periodic image's first layer lands one spacing above the
    top layer rather than on it.

    A lead is frozen bulk (``engines/transport.md`` § 2a.9), so its
    layers sit where the builder put them and the spacing is read off
    rather than averaged; whether they share it is
    :func:`uneven_layers`'s to say.

    Raises ``ValueError`` on fewer than 2 layers, where there is no
    spacing to measure.
    """
    n = len(layer_z)
    if n < 2:
        raise ValueError(
            "it is one atomic layer, which gives no repeat length along z: "
            "label at least two whole layers as the lead")
    diffs = np.diff(np.asarray(layer_z, dtype=float))
    d_interlayer = float(diffs[outer])
    z_span = float(layer_z[-1] - layer_z[0])
    z_period = z_span + d_interlayer
    return z_period, d_interlayer, n


def uneven_layers(layer_z: Sequence[float],
                  tol_ang: float = UNIFORM_SPACING_TOL_ANG) -> Optional[str]:
    """Why a lead's layers do not share one spacing -- naming the spacings
    -- when they differ by more than *tol_ang*; ``None`` when they share it
    or there are fewer than two.  Said, never a stop (the user,
    2026-11-18): the lead is built on its outer spacing
    (:func:`bulk_z_period`)."""
    if len(layer_z) < 2:
        return None
    diffs = np.diff(np.asarray(layer_z, dtype=float))
    # max - min, not each gap against an average of them: a reference
    # drawn from the same numbers moves with them.
    spread = float(diffs.max() - diffs.min())
    if spread <= tol_ang:
        return None
    return (f"its atomic layers are not evenly spaced: "
            f"{', '.join(f'{g:.4f}' for g in diffs)} A apart "
            f"(a spread of {spread:.4f} A, more than {tol_ang:.4f} A).  The "
            f"lead is built repeating the spacing at its outer end, away "
            f"from the molecule, so the lead computed is not these layers.  "
            f"A lead's layers keep the spacing the metal was built with, so "
            f"either the lead label cuts through a layer (label whole "
            f"layers), or these atoms were not frozen and moved.")


# --------------------------------------------------------------------- #
#  Reading a lattice constant back OUT of a relaxed result                #
# --------------------------------------------------------------------- #

#: Fractional width of the nearest-neighbour shell.  6% holds a relaxed
#: crystal's jitter and is far narrower than the gap to the second shell
#: (√2 ≈ 1.414 d), so a "neighbour" cannot quietly become a next-nearest one.
NN_SHELL_TOL = 0.06

#: Below this, two positions are the same point, not two atoms.  Only used to
#: drop an atom's distance to ITSELF at the identity translation -- its
#: distances to its own periodic IMAGES are real and are counted, which is what
#: makes this correct on a one-atom primitive cell where the nearest neighbour
#: IS an image.
_SAME_POINT_ANG = 1e-9


@dataclass(frozen=True)
class FccMeasurement:
    """What a relaxed bulk result says its lattice constant is.

    ``a`` is the CONVENTIONAL cubic edge, from ``a = √2 · d_nn``.
    """

    #: Å — the closest two atoms get, periodic images included.
    d_nn: float
    #: Å — the conventional cubic edge implied by ``d_nn``.
    a: float
    #: How many neighbours an atom has in that shell; the MEDIAN over atoms,
    #: so a surface layer cannot drag the answer down.  12 for bulk fcc.
    coordination: int
    #: Å — the next distinct distance, or ``None`` if there is not one.  In
    #: fcc it sits at ``√2 · d_nn``; that ratio is the cheap catch for a
    #: distorted or non-cubic result.
    second_shell: Optional[float]
    #: How many atoms the measurement was taken over.
    n_atoms: int


#: How many separations :func:`nearest_image` takes at a time: each one's
#: neighbour shell (up to 27 images) held for its block alone -- a few MB.
_IMAGE_BLOCK = 8192


def image_shifts(cell, axes: Sequence[int]) -> np.ndarray:
    """THE ONE IMAGE RULE's translations (`model/structure-periodicity.md`
    § 2): the lattice translations of the neighbour shell along the lattice
    vectors ``axes`` may step -- -1, 0 or 1 cells along each of them, none
    along the rest -- the identity included, in the order ``(i, j, k)``
    with ``i`` outermost; (shifts, 3), Å.  Which axes may be stepped is the
    caller's question, answered by the axis kinds: an isolated axis's
    images are the box's artefact, a periodic or transport axis's the
    structure's own."""
    box = np.asarray(cell, dtype=float).reshape(3, 3)
    ranges = [(-1, 0, 1) if i in set(axes) else (0,) for i in range(3)]
    steps = np.array([(i, j, k) for i in ranges[0] for j in ranges[1]
                      for k in ranges[2]], dtype=float)
    return steps @ box


def nearest_image(vectors, cell, axes: Sequence[int]) -> np.ndarray:
    """THE NEAREST IMAGE of each separation along the lattice vectors
    ``axes`` (`model/structure-periodicity.md` § 2): its fractional parts
    along those axes wrapped to the nearest image, then the shortest of it
    over the neighbour shell (:func:`image_shifts`) -- exact rather than
    merely usually right on a skewed cell; an axis not in ``axes`` never
    wrapped.  ``vectors`` (..., 3), Å; returns them so, each the separation
    to the nearest image.  A cell with no volume is refused by name: it has
    no images."""
    v = np.asarray(vectors, dtype=float)
    axes = sorted(set(int(i) for i in axes))
    if not axes:
        return v.copy()
    box = np.asarray(cell, dtype=float).reshape(3, 3)
    if abs(float(np.linalg.det(box))) < ZERO_VOLUME_TOL:
        raise ValueError("this cell has no volume, so there are no periodic "
                         "images to reach")
    flat = v.reshape(-1, 3)
    frac = flat @ np.linalg.inv(box)
    frac[:, axes] -= np.round(frac[:, axes])
    wrapped = frac @ box
    shifts = image_shifts(box, axes)
    out = np.empty_like(wrapped)
    # A BLOCK OF SEPARATIONS AT A TIME (`model/structure-periodicity.md`
    # § 2): each separation's shell held for its block alone, so the shell
    # never multiplies the memory a large structure's pairs take.
    for start in range(0, len(wrapped), _IMAGE_BLOCK):
        block = wrapped[start:start + _IMAGE_BLOCK]
        near = block[:, None, :] + shifts[None, :, :]
        pick = np.linalg.norm(near, axis=2).argmin(axis=1)
        out[start:start + _IMAGE_BLOCK] = near[np.arange(len(block)), pick]
    return out.reshape(v.shape)


def measure_fcc(positions, cell) -> FccMeasurement:
    """Measure the fcc lattice constant from ATOMS, not from the cell.

    **Why the atoms.**  The cell of a relaxed result may be conventional cubic
    (edge ``a``), primitive rhombohedral (edge ``a/√2``), or the user's own
    m×n×N layered lead cell (edge ``m·a/√2``) -- three different relations to
    ``a``, and the file does not say which.  Reading the cell means guessing
    the user's convention.  The nearest-neighbour distance assumes nothing:
    whatever the box, the closest two atoms in an fcc crystal are ``a/√2``
    apart.

    Distances are taken under the **minimum image convention**: fractional
    deltas are wrapped to the nearest image and then checked against the 27
    surrounding translations, which is exact rather than merely usually right
    on a skewed cell.

    NOT :func:`validation.geometry._min_image_distance`, and the difference
    matters: that one EXCLUDES the identity translation on purpose, because it
    asks "how close does this molecule sit to its periodic copies" -- an
    artefact question.  This one asks for the nearest neighbour, which in a
    supercell is overwhelmingly an in-cell atom.  Handing this job to that
    function returns the distance across the box boundary and calls it a bond.

    Raises ``ValueError`` on fewer than two atoms or a cell with no volume --
    both are cases where there is no distance to report rather than a distance
    that happens to be wrong.
    """
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    box = np.asarray(cell, dtype=float).reshape(3, 3)
    n = int(pos.shape[0])
    if n < 1:
        # ONE ATOM IS ENOUGH: a primitive fcc cell holds exactly one atom
        # whose twelve nearest neighbours are its own periodic images --
        # precisely the case the image handling below exists for.
        raise ValueError("there are no atoms of that element to measure")
    if abs(float(np.linalg.det(box))) < ZERO_VOLUME_TOL:
        raise ValueError(
            "this cell has no volume, so there are no periodic images to "
            "measure against")

    inv = np.linalg.inv(box)
    whole = image_shifts(box, (0, 1, 2))   # (27, 3): the one image rule's

    d_nn = float("inf")
    per_atom: List[np.ndarray] = []
    for i in range(n):
        frac = (pos - pos[i]) @ inv            # (n, 3)
        frac -= np.round(frac)                 # nearest image
        near = frac @ box                      # (n, 3), cartesian
        d = np.linalg.norm(near[:, None, :] + whole[None, :, :], axis=2)
        d = d.reshape(-1)
        # Only the exact self-at-the-identity-translation is dropped.  Taking a
        # minimum over the 27 images first would have dropped an atom's own
        # images WITH it -- and on a one-atom primitive cell those are the only
        # neighbours there are, so the function would have had nothing to
        # measure and said so, wrongly.
        d = d[d > _SAME_POINT_ANG]
        if d.size:
            per_atom.append(d)
            d_nn = min(d_nn, float(d.min()))

    if not per_atom or not np.isfinite(d_nn):
        raise ValueError("no two atoms are a measurable distance apart")

    shell = d_nn * (1.0 + NN_SHELL_TOL)
    counts = [int((d <= shell).sum()) for d in per_atom]
    # A crystal whose every measured distance falls inside the first shell has
    # no second shell to report -- one image cage and nothing beyond it.  That
    # is a `None`, not an empty concatenate.
    beyond = [d[d > shell] for d in per_atom]
    beyond = [chunk for chunk in beyond if chunk.size]
    second = float(np.concatenate(beyond).min()) if beyond else None

    return FccMeasurement(
        d_nn=d_nn,
        a=float(d_nn / _NEAREST_NEIGHBOUR["fcc"]),    # the one ratio
        coordination=int(np.median(counts)) if counts else 0,
        second_shell=second,
        n_atoms=n,
    )


# --------------------------------------------------------------------- #
#  Does the boundary continue the crystal?                                #
# --------------------------------------------------------------------- #

#: Two atoms closer than this across the boundary are colliding, not bonded.
SEAM_COLLISION_ANG = 0.5

#: How far a lateral offset may sit from a reference and still be called it.
#: 0.3 A is well under the smallest real registry step -- a/sqrt(6) = 1.67 A
#: on fcc(111), the tightest of the three (fcc(100) a/2 = 2.04, fcc(110) 2.50)
#: -- and well over any relaxation jitter in a frozen outer layer.
#: (1.44 A = a/(2*sqrt(2)) is the fcc(110) INTERLAYER spacing, measured along
#: z; it is not a registry step, and it is not (111)'s.)
SEAM_STEP_TOL_ANG = 0.3

#: How many interlayer spacings of room mean the boundary is VACUUM rather
#: than a seam.
#:
#: A boundary is only a seam when the two faces are close enough to be
#: bonded.  Open it wider and there is no crystal there to continue -- there
#: is a free surface, which is what a slab calculation WANTS.
#:
#: Without this the registry test answers a question nobody asked: a slab
#: built beside a molecule gets a box tall enough for both, and its faces came
#: back `continues` across 7.5 Å of empty space because the two layers
#: happened to land on matching sites.  Registry agreement across vacuum is a
#: coincidence, not a crystal.
#:
#: 1.5 sits above any real relaxation (the measured `Au-BDT-Au` seam holds at
#: 1.0000 -- 2.4008 Å across a 2.4006 Å spacing) and far below the several
#: spacings of room that even a thin vacuum layer opens.
#:
#: ONE RULE FOR "IS THIS BOUNDARY VACUUM", along any axis: the transport
#: settings gate asks it too, of the room at the transport boundary against
#: the lead's layer spacing (:func:`transport_room`) and of the lead's reach
#: across a periodic transverse boundary against its own bond
#: (:func:`transverse_reach`) -- `engines/transport.md` § 6.1c, I12.
SEAM_VACUUM_FACTOR = 1.5


@dataclass(frozen=True)
class SeamVerdict:
    """What the periodic boundary does to the crystal."""

    #: ``continues`` · ``eclipsed`` · ``twin`` · ``collision`` ·
    #: ``vacuum`` · ``unknown``
    verdict: str
    #: Å — the closest approach across the boundary.  NOT the same number as
    #: :attr:`z_room`: where consecutive layers sit laterally offset, the
    #: nearest atom across the boundary is further than the layers are apart.
    gap: float
    #: Å — the VERTICAL room at the boundary, top face to the imaged bottom
    #: one.  This is what decides collision and vacuum, because it is what
    #: "is there space for a layer here" actually asks.
    z_room: float
    #: Å — the lateral offset across the boundary, shortest representative.
    seam_step: Tuple[float, float]
    #: One sentence naming what is wrong, or ``None`` when it continues.
    message: Optional[str] = None
    #: Layers per stacking period, MEASURED from this structure -- not taken
    #: from :data:`STACKING_PERIOD`.  Compare it against the plane's expected
    #: period to catch a slab too thin to determine its own stacking: two
    #: layers of (111) are ``A,B``, which is fcc and hcp alike, so the boundary
    #: continues them as a 2-period stack that is not gold's.  ``None`` when no
    #: period could be measured.
    period: Optional[int] = None


def _shortest_lateral(a_xy: np.ndarray, b_xy: np.ndarray) -> np.ndarray:
    """The shortest lateral displacement from layer ``a`` to layer ``b``.

    Not a centroid difference and not a corner-atom difference: a layer is a
    finite patch, so translating it changes which atom sits at the corner and
    changes the centroid too when the patches differ.  The shortest
    atom-to-atom displacement is canonical for two lattices of the same shape
    -- it is the registry offset reduced to its smallest representative, with
    no choice of marker to get wrong.

    THE SEAM AND THE IN-SLAB REFERENCE ARE MEASURED BY THIS SAME FUNCTION,
    which is what makes them comparable: whatever convention the reduction
    lands on applies to both, so the modulo-the-lattice ambiguity cancels
    instead of having to be resolved.
    """
    d = b_xy[None, :, :] - a_xy[:, None, :]              # (na, nb, 2)
    flat = d.reshape(-1, 2)
    return flat[int(np.argmin(np.linalg.norm(flat, axis=1)))]


def _failing_condition(n_layers: int, period: Optional[int]) -> str:
    """Which of `junction-cell.md`'s two conditions this structure breaks.

    The contract requires the warning to NAME the failing condition, and the
    condition does not follow from the verdict -- the real `Au-BDT-Au`
    junction is `eclipsed` with 6 layers per side, which is a whole number of
    periods, so § 3.1 HOLDS there and only the mirror is wrong.

    So it is measured: the layer count is the one that fails when the layers
    are not a whole number of stacking periods; otherwise the placement is.
    Only the structure as handed over is examined -- for a junction that is
    both electrodes together, so this counts every layer, not one side's.
    """
    if period and n_layers % period:
        return (f"The LAYER COUNT is what fails: "
                f"{n_layers} layers is not a whole number of "
                f"{period}-layer stacking periods")
    return ("The PLACEMENT is what fails: the layer "
            "count is a whole number of stacking periods, so it is where the "
            "layers were put -- mirrored rather than translated")


def _coincide(a_xy: np.ndarray, b_xy: np.ndarray) -> float:
    """How far layer ``b`` sits from layer ``a`` laterally, in Angstrom.

    Zero means the two layers occupy the SAME registry -- the same lateral
    sites, however the patches are wrapped.
    """
    return float(np.linalg.norm(_shortest_lateral(a_xy, b_xy)))


def classify_seam(positions, cell) -> SeamVerdict:
    """Does the cell boundary continue the crystal, and if not, how not?

    Compares the BOTTOM layer's image one cell up against the layers actually
    in the slab, and reports **which one it lands on**.

    **The distance alone is not the test** (`junction-cell.md` § 3.1): a twin
    has the correct bulk bond length, so a distance check passes it.  Only the
    registry separates continuation from a twin.

    **AND THE REGISTRY IS NOT TESTED BY ARITHMETIC.**  Comparing the seam's
    lateral step against the in-slab step fails, directly or reduced modulo
    the cell: consecutive layers step by `period` DIFFERENT vectors that agree
    only modulo the PRIMITIVE lattice, while the cell on hand is the
    SUPERCELL's, m times larger.

    So this asks the question that has an answer without any lattice
    arithmetic: **which layer of this slab does the imaged one coincide
    with?**  In a crystal of period `p`, the layer above the top is a repeat
    of the one `p` below it, so:

    ==================  ==========================================
    the image lands on  verdict
    ==================  ==========================================
    layer ``N - p``     ``continues`` -- the crystal carries on
    the top layer       ``eclipsed`` -- stacking repeats, not advances
    layer ``N - 2``     ``twin`` -- right bond, reversed stacking
    ==================  ==========================================

    ``p`` is the slab's OWN period, measured here rather than passed in, so
    the plane never has to be stated and a strained or unusual slab is judged
    on what it is.

    A WARNING, NEVER A REFUSAL, is the caller's job -- an eclipsed seam is
    wrong for a periodic crystal and harmless in a relaxation whose outer
    layers are frozen, and only the caller knows which it is running.
    """
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    box = np.asarray(cell, dtype=float).reshape(3, 3)

    def unknown(why):
        return SeamVerdict("unknown", float("nan"), float("nan"),
                            (0.0, 0.0), why)

    if pos.shape[0] < 2:
        return unknown("fewer than two atoms: there is no seam to classify")
    layers = detect_layers(pos[:, 2])
    if len(layers) < 2:
        return unknown(
            "this structure has one atomic layer, so there is nothing for the "
            "boundary to continue")

    def _at(z):
        return pos[np.abs(pos[:, 2] - z) < LAYER_TOL_ANG]

    sets = [_at(z) for z in layers]
    if any(len(a) == 0 for a in sets):
        return unknown("a layer came back empty")
    N = len(sets)
    top = sets[-1]
    # ONE CELL UP is along whichever of +c and -c points up: the two are one
    # lattice, and a cell picked top atom first states c pointing down.
    up = sets[0] + c_up(box)

    gap = float(np.linalg.norm(
        up[None, :, :] - top[:, None, :], axis=2).min())
    # THE ROOM AT THE BOUNDARY IS VERTICAL, and the two are not the same
    # number: where consecutive layers sit laterally offset, the nearest atom
    # ACROSS the boundary is further than the layers are apart (on a padded
    # fcc(110) boundary, 2.04 Å of reach across a 1.44 Å spacing).  So room is
    # measured up, and `gap` is reported as the closest approach it is.
    z_room = float(up[:, 2].min() - top[:, 2].max())
    seam_step = tuple(float(v) for v in _shortest_lateral(top[:, :2], up[:, :2]))

    spacing = float(np.median(np.diff(layers))) if len(layers) >= 2 else 0.0

    if z_room < SEAM_COLLISION_ANG:
        return SeamVerdict(
"collision", gap, z_room, seam_step, period=None,
            message=(f"the boundary leaves {z_room:.2f} Å of room -- the box is "
                     f"not padded, and no engine can use it"))

    if spacing > 0 and z_room > SEAM_VACUUM_FACTOR * spacing:
        return SeamVerdict(
"vacuum", gap, z_room, seam_step, period=None,
            message=(f"the boundary is {z_room:.2f} Å of vacuum, against a "
                     f"{spacing:.2f} Å layer spacing -- a free surface, not a "
                     f"seam.  Nothing continues across it, and for a slab "
                     f"nothing should"))

    # THE SLAB'S OWN STACKING PERIOD, measured: the smallest step at which a
    # layer repeats.  Measured rather than taken from STACKING_PERIOD so the
    # plane never has to be stated, and so a slab that is not what it claims
    # is judged on what it is.
    #
    # The search runs over the slab's layers PLUS the imaged one, because a
    # slab exactly one period tall has no repeat inside it -- layer 0 comes
    # back only across the boundary.
    stack = sets + [up]
    period = next((p for p in range(1, N + 1)
                   if _coincide(stack[0][:, :2], stack[p][:, :2])
                   < SEAM_STEP_TOL_ANG), None)

    # CONTINUES FIRST: the image on layer ``N - period`` is the crystal's
    # own repeat -- and where the period is one layer (a chain, every layer
    # on one site), that layer IS the top one, so "the same sites" is the
    # crystal carrying on, never an eclipse.
    if period is not None \
            and _coincide(stack[N - period][:, :2], up[:, :2]) \
            < SEAM_STEP_TOL_ANG:
        return SeamVerdict(
"continues", gap, z_room, seam_step, period=period)
    if _coincide(top[:, :2], up[:, :2]) < SEAM_STEP_TOL_ANG:
        return SeamVerdict(
"eclipsed", gap, z_room, seam_step, period=period,
            message=("the layers across the boundary sit on the same sites, "
                     "so the stacking repeats where it should advance.  "
                     + _failing_condition(N, period) +
                     ".  Wrong for a periodic crystal, harmless in a "
                     "relaxation whose outer layers are frozen"))
    if N >= 2 and _coincide(sets[-2][:, :2], up[:, :2]) < SEAM_STEP_TOL_ANG:
        return SeamVerdict(
"twin", gap, z_room, seam_step, period=period,
            message=("the boundary is a mirror twin: the bond length is right "
                     "but the stacking reverses there, so the crystal does "
                     "not continue.  " + _failing_condition(N, period) +
                     ".  Change the layer count or the starting registry"))
    return SeamVerdict(
"unknown", gap, z_room, seam_step, period=period,
        message=("the layer across the boundary matches none of this slab's "
                 "own layers, so the boundary is neither a continuation, a "
                 "twin, nor an eclipse"))


# --------------------------------------------------------------------- #
#  Where a transport structure's crystal continues, is there vacuum?     #
#  (`engines/transport.md` § 6.1c, I12)                                  #
# --------------------------------------------------------------------- #

def c_up(box: np.ndarray) -> np.ndarray:
    """The lattice vector one cell UP along ``c`` -- ``c`` or ``-c``,
    whichever has the larger z: the two are one lattice, and a cell picked
    top atom first states ``c`` pointing down (a mirrored cell, said and
    never refused)."""
    c = np.asarray(box, dtype=float).reshape(3, 3)[TRANSPORT_AXIS]
    return c if c[TRANSPORT_AXIS] >= 0.0 else -c


def transport_room(positions, cell,
                   leads: Sequence[Sequence[int]]
                   ) -> Tuple[float, Optional[float]]:
    """``(room, spacing)`` at the transport boundary, the cell's ``c``.

    *room* is VERTICAL, as :func:`classify_seam` measures a seam's -- the
    lowest atom's image one cell up, less the highest atom -- over every atom,
    since whatever sits outermost is what meets its image.  *spacing* is the
    median step between atomic layers WITHIN each lead of *leads* (index
    lists, one per lead), pooled: measured lead by lead, so the jump from one
    lead to the other across the molecule never counts as a step.  ``None``
    when no lead has two layers, and so no spacing to measure.

    Transport runs along ``c`` = z (`kmesh.TRANSPORT_AXIS`), as the seam
    rule and the device's k-grid assume; the vertical room reads ``c``'s z
    component.
    """
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    box = np.asarray(cell, dtype=float).reshape(3, 3)
    z = pos[:, TRANSPORT_AXIS]
    room = float(z.min() + c_up(box)[TRANSPORT_AXIS] - z.max())
    steps: List[float] = []
    for lead in leads:
        layers = detect_layers(z[list(lead)])
        steps += [float(s) for s in np.diff(layers)]
    return room, (float(np.median(steps)) if steps else None)


def transverse_reach(positions, cell, axis: int,
                     lead: Sequence[int]) -> Tuple[float, Optional[float]]:
    """``(reach, bond)`` across the boundary of the transverse *axis*.

    *reach* is the shortest distance from a lead atom to the image of a lead
    atom one lattice vector along *axis* -- the other two vectors free to step
    by one either way, so a hexagonal cell's diagonal neighbour counts.  A
    surface the lead tiles is bonded across its boundary as it is inside, so
    the reach is its own bond; vacuum makes it longer.  *bond* is the lead's
    shortest interatomic distance inside the cell, ``None`` for a one-atom
    lead.  Distance against distance, both in 3-D: comparing a 3-D reach with
    a 1-D spacing is what called a padded fcc(110) seam vacuum
    (:func:`classify_seam`).
    """
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)[list(lead)]
    box = np.asarray(cell, dtype=float).reshape(3, 3)
    o1, o2 = (ax for ax in range(3) if ax != axis)
    pair = pos[:, None, :] - pos[None, :, :]            # (N, N, 3)
    reach = min(
        float(np.linalg.norm(pair + s * box[axis] + m * box[o1]
                             + n * box[o2], axis=2).min())
        for s in (1, -1) for m in (-1, 0, 1) for n in (-1, 0, 1))
    if len(pos) < 2:
        return reach, None
    inside = np.linalg.norm(pair, axis=2)
    return reach, float(inside[~np.eye(len(pos), dtype=bool)].min())


#: Layers per stacking period, by fcc surface.  (111) is ABCABC, the
#: others ABAB -- so a seam only continues the crystal when the layer
#: count is a whole multiple (junction-cell.md § 3.1).  Its keys, in their
#: order, are the surfaces the slab builder makes and the Slab panel lists
#: (`modify.SUPPORTED_FCC_PLANES`).
#:
#: Served to the Slab panel by /api/modify/meta, which is the whole
#: reason it is a table rather than a function: the note re-renders as the
#: user types a layer count, so the arithmetic happens client-side and only
#: the crystallography travels.  A plane absent from this table means "not
#: known" -- the note then says nothing instead of asserting a verdict.
STACKING_PERIOD = {"100": 2, "110": 2, "111": 3}


#: WHICH REFLECTIONS A LATTICE CENTRING ALLOWS -- the one fact the spacing
#: below is derived from, written once per crystal system.
#:
#: A plane's atomic spacing is NOT the naive cubic `a/sqrt(h^2+k^2+l^2)`:
#: a centred lattice has extra planes between the ones the Miller indices
#: name, and the real repeat is the FIRST ALLOWED reflection along that
#: direction.  fcc allows h,k,l all the same parity; bcc allows h+k+l even.
#: That single rule is why fcc(111) is `a/sqrt(3)` while fcc(100) is `a/2`
#: and fcc(110) is `a/(2*sqrt(2))` rather than `a` and `a/sqrt(2)`.
_CENTRING_ALLOWS = {
    "fcc": lambda h, k, l: (h % 2) == (k % 2) == (l % 2),
    "bcc": lambda h, k, l: (h + k + l) % 2 == 0,
    "sc":  lambda h, k, l: True,
}

#: Nearest-neighbour distance as a multiple of the cubic lattice constant.
#: fcc: the face diagonal halved; bcc: the body diagonal halved; sc: the edge.
_NEAREST_NEIGHBOUR = {
    "fcc": _math.sqrt(2.0) / 2.0,
    "bcc": _math.sqrt(3.0) / 2.0,
    "sc":  1.0,
}


def _lattice_constant(a) -> float:
    """A lattice constant as both cubic rules read it: a positive length in
    Angstrom, read as every door reads a number (`units.finite_number`: never
    a truth value, a text, NaN or an infinity) -- the one check
    (`science/junction-cell.md` § 2.1, § 2.2)."""
    from .units import finite_number
    value = finite_number(a)
    if value is None or not value > 0.0:
        raise ValueError(f"lattice constant must be a positive length in "
                         f"Angstrom; got {a!r}")
    return value


def parse_miller(plane: str) -> Tuple[int, int, int]:
    """``"111"`` -> ``(1, 1, 1)``.  Single-digit indices only, which is
    every surface a slab builder offers; a two-digit index would need a
    separator and nothing asks for one."""
    text = str(plane).strip()
    if len(text) != 3 or not text.isdigit():
        raise ValueError(
            f"surface {plane!r} must be three single-digit Miller indices, "
            f"e.g. '111', '100', '110'")
    return (int(text[0]), int(text[1]), int(text[2]))


def interplanar_spacing(system: str, plane: str, a: float) -> float:
    """Distance (Å) between adjacent ATOMIC layers of *plane*, for a cubic
    crystal of type *system* with lattice constant *a*.

    **One rule, not a table of surfaces.**

    *a* is stated by the caller and never defaulted: which reference a
    number came from (experimental, PBE, measured) changes it by ~2%, and a
    silent default makes the result impossible to validate without reading
    this file *(user, 2026-09-22)*.

    Verified against ASE's own slabs at a = 4.0782 Å to 6 dp:
    (100) 2.039100, (110) 1.441861, (111) 2.354550.
    """
    a = _lattice_constant(a)
    allows = _CENTRING_ALLOWS.get(str(system).lower())
    if allows is None:
        raise ValueError(
            f"no interplanar-spacing rule is known for crystal system "
            f"{system!r}; this answers cubic systems "
            f"({', '.join(sorted(_CENTRING_ALLOWS))}).  A hexagonal system "
            f"needs c/a and Miller-Bravais indices, which is a second rule "
            f"rather than a row here.")
    h, k, l = parse_miller(plane)
    if (h, k, l) == (0, 0, 0):
        raise ValueError("(000) is not a plane")
    # THE FIRST ALLOWED REFLECTION along this direction.  Bounded because
    # doubling once is enough for every centring above -- the guard is
    # against a future centring whose rule never admits this direction.
    for m in (1, 2, 3, 4):
        if allows(m * h, m * k, m * l):
            return a / _math.sqrt((m * h) ** 2 + (m * k) ** 2 + (m * l) ** 2)
    raise ValueError(
        f"no allowed reflection along ({h}{k}{l}) for a {system} lattice")


def nearest_neighbour_distance(system: str, a: float) -> float:
    """Closest atom-atom distance (Å) in a cubic crystal of type *system*.
    The bond length a seam is compared against (`junction-cell.md` § 3.1)."""
    a = _lattice_constant(a)
    factor = _NEAREST_NEIGHBOUR.get(str(system).lower())
    if factor is None:
        raise ValueError(
            f"no nearest-neighbour rule is known for crystal system "
            f"{system!r}; this answers cubic systems "
            f"({', '.join(sorted(_NEAREST_NEIGHBOUR))}).")
    return a * factor
