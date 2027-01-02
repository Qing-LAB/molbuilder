"""Sidecar-aware validators (frozen-atoms / region labels).

Per docs/model/structure-molstruct.md the user attaches metadata to
a structure via a ``.molstruct.json`` sidecar: regions, frozen-atom
indices, generator-input echo.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Tuple

from ..issues import Issue
# A RECORD IS SAID IN ITS WRITER'S WORDS (`model/parse.md` § 5b.1): the
# engine, a force, the relaxation's clause -- one composer for the record's
# own `said` and for this check.
from ..engine_table import engine_words
from ..parse.contract import (held_atoms_of, relaxation_judged_force,
                              relaxation_record_words)
from ..units import UNIT_ON_A_PAGE, force_words
from ..structure import FROZEN_LABEL, Structure


def check_frozen_atoms_consumed(struct: Structure, *,
                                   calculation: str,
                                   engine: str,
                                   honored: bool,
                                   reason_when_dropped: str = "",
                                   ) -> List[Issue]:
    """Three-stage contract: warn when the structure holds atoms for
    ``calculation`` (its one read, ``Structure.held_atoms``, told the kind's
    ``holds_for_spectrum``) -- the user asked SOMETHING be held fixed -- but
    the engine emission path is going to silently drop the constraint.

    Two callsites:
      * SIESTA: ``honored`` is False when ``cfg.relax_type == 'none'``
        (no MD block emitted, so Geometry.Constraints does nothing).
      * PySCF: ``honored`` is False when ``cfg.optimize == False``
        (single-point energy, no relaxation).

    When honored is True we emit an INFO-severity Issue so the user
    sees an explicit "N atoms held fixed during relaxation" line in
    the preflight panel, not just a silent emission.
    """
    from ..kind_table import kind
    n = len(struct.held_atoms(
        for_spectrum=kind(calculation).holds_for_spectrum))
    if n == 0:
        return []
    if not honored:
        return [Issue(
            "warn",
            (f"Structure has {n} frozen atom(s) (the {FROZEN_LABEL} "
             f"label), but {engine} won't honor them: "
             f"{reason_when_dropped}.  Either change the config to a "
             f"mode that supports constraints, or clear the label on the "
             f"Molbuilder tab if you want a free relaxation."),
            "config.frozen_atoms",
        )]
    return [Issue(
        "info",
        (f"{n} atom(s) held fixed during {engine} relaxation "
         f"(the {FROZEN_LABEL} label)."),
        "config.frozen_atoms",
    )]


def check_electrode_labels_are_frozen(struct: Structure, *,
                                      calculation: str) -> List[Issue]:
    """**The first validation of a junction** — are the labeled electrodes
    the fixed atoms?

    `engines/transport.md` § 4 and the one-structure design: a junction is
    ONE file carrying the frozen leads at both ends and the relaxed bridge
    between them, and transport takes the lead atoms **out of that file** by
    their label. The leads must come through the relaxation untouched, or the
    self-energies attach to a geometry that is not the bulk they claim to be.

    **There is already a check for that, and it is not this one.**
    `transport.wizard.extract_electrode_model` asks it of a lead whose atoms
    are not frozen, or that moved from the geometry the relaxation started
    from. These checks warn. They never stop a run. And they come **too
    late**: they run when transport composes, which is after the relaxation
    has been paid for. Label the leads, forget to freeze them, and
    nothing objects until a metal junction's relaxation has already run and
    must be thrown away.

    So this asks the same question one step earlier, where it is cheap — and
    where it is still ACTIONABLE, because the run has not happened yet. That
    is the whole of what this adds; a transport calculation citing the
    relaxation says it again (`transport.wizard`), and this is what makes it
    avoidable.

    **A warning, never a stop** (the user, 2026-11-18): a person may
    deliberately relax the whole junction once before freezing the leads for
    the run that counts.  ``calculation`` the relaxation's kind: what it
    holds, its fact handed to the structure's one rule.
    """
    from ..transport.sort import ELECTRODE_LABELS

    lead_idx = {i for name, idxs in struct.labels().items()
                if name in ELECTRODE_LABELS for i in idxs}
    if not lead_idx:
        return []
    from ..kind_table import kind
    frozen = set(struct.held_atoms(
        for_spectrum=kind(calculation).holds_for_spectrum))
    loose = sorted(lead_idx - frozen)
    if not loose:
        return []
    shown = struct.atoms_named(loose, limit=6)
    return [Issue(
        "warn",
        (f"{len(loose)} atom(s) carry a lead label but are NOT frozen: "
         f"{shown}.  A transport calculation takes the lead atoms out of "
         f"this structure by that label as the bulk metal on each side, so "
         f"they should come through this relaxation unmoved -- and nothing "
         f"holds them here.  To keep them still, add them to the "
         f"{FROZEN_LABEL} region on the Molbuilder tab before running this; "
         f"if they move, a transport calculation citing this relaxation "
         f"computes leads that are not the bulk, and says so."),
        "structure.electrode_frozen",
    )]


def check_junction_boundary(struct: Structure, cell=None, *,
                            whole_structure_is_the_lead: bool = False,
                            vacuum: bool = True) -> List[Issue]:
    """**The room at the transport boundary is one layer spacing of the
    lead** — I12, both ways (`engines/transport.md` § 6.1c): the leads
    continue through the boundary of ``c`` into the periodic image, so the
    room there is one interlayer spacing of the lead.  Above
    `cell.SEAM_VACUUM_FACTOR` spacings it is vacuum, and the lead is a
    surface; below the same factor's inverse the two leads' end layers meet
    through the image — a collision — and the seed's SCF, TranSIESTA's
    Hamiltonian and its Hartree reference plane are all taken on a fused
    cell (TranSIESTA then "removes the elements which connect electrodes
    across the device region"; found on the 2026-10-08 road walk, plan
    § 5x.7).

    Measured from the lead (TD3): the spacing is the lead's own, the room
    the cell's.  A junction is a structure carrying electrode labels; an
    electrode rung's structure IS the lead and carries none, which the
    transport kind gate says with ``whole_structure_is_the_lead``.  A
    **warning** wherever it is asked -- at a junction's relaxation and at
    every transport rung (`validation.transport.validate_transport_kind`)
    -- never a stop (the user, 2026-11-18).  ``vacuum=False``
    leaves the
    vacuum half unsaid: a junction relaxed in a padded cell is told to add
    vacuum by the molecule's own advice (`cell.vacuum_thin`), and the two
    must never both fire -- only the transport rungs call a padded
    boundary wrong.
    """
    from ..cell import SEAM_VACUUM_FACTOR, transport_room
    from ..kmesh import TRANSPORT_AXIS
    from ..transport.sort import ELECTRODE_LABELS
    leads = [idx for label, idx in struct.labels().items()
             if label in ELECTRODE_LABELS and idx]
    n = getattr(struct, "n_atoms", 0)
    # A LEAD'S OWN STAGE: the structure is the lead, labelled nowhere.
    lead_alone = not leads
    if lead_alone:
        if not whole_structure_is_the_lead or not n:
            return []
        leads = [list(range(n))]
    box = cell if cell is not None else getattr(struct, "cell", None)
    if box is None or not n:
        return []
    room, spacing = transport_room(struct.positions, box, leads)
    if spacing is None:
        return [Issue(
            "warn",
            f"the lead has fewer than two atomic layers, so its layer "
            f"spacing -- and whether the {room:.2f} Å between the two leads "
            f"across the cell's edge along z is right -- cannot be "
            f"measured.",
            where="cell.transport_vacuum")]
    # THE CELL'S LENGTH ALONG z, whichever way c points: the one rule's
    # (`cell.c_up`, +c and -c one lattice).
    from ..cell import c_up
    c_now = float(c_up(box)[TRANSPORT_AXIS])
    # WHERE THE ROOM IS, and THE WAY OUT both findings name: on a junction,
    # between its two leads, closed on the Cell page; on a lead's own stage,
    # between the lead and its own repeat, whose cell molbuilder builds from
    # the junction's labelled layers.
    if lead_alone:
        between = "between the lead and its own repeat"
        closes = ("The lead's cell is built from the junction's labelled "
                  "lead layers, so check those layers on the junction.")
    else:
        between = "between the two leads"
        closes = (f"On the Cell page, set the cell's length along z to "
                  f"{c_now - room + spacing:.3f} Å so the gap is one layer "
                  f"spacing.")
    if room > SEAM_VACUUM_FACTOR * spacing:
        if not vacuum:
            return []
        return [Issue(
            "warn",
            f"along the transport direction (z) the cell leaves "
            f"{room:.2f} Å {between} across its edge -- "
            f"{room / spacing:.1f} times the lead's {spacing:.2f} Å layer "
            f"spacing.  The metal should continue across that edge as the "
            f"bulk does, one layer spacing apart; this much room is empty "
            f"space, so the lead ends in a surface instead.  "
            f"{closes}",
            where="cell.transport_vacuum")]
    if room < spacing / SEAM_VACUUM_FACTOR:
        return [Issue(
            "warn",
            f"along the transport direction (z) the cell leaves only "
            f"{room:.2f} Å {between} across its edge -- "
            f"{room / spacing:.1f} of the lead's {spacing:.2f} Å layer "
            f"spacing -- so the end layers overlap there, and every stage "
            f"computes them run into each other.  "
            f"{closes}",
            where="cell.transport_collision")]
    return []


def _held_sets_compared(struct: Structure, rec: Mapping[str, Any], *,
                        calculation: str
                        ) -> Optional[Tuple[int, int, List[int]]]:
    """``(held then, held now, freed)`` when a relaxation record's held set
    is not the set ``calculation`` holds of this structure -- a vibration's
    both held labels (``Structure.held_atoms``, handed the kind's fact,
    `engines/vibration.md` § 2.3a) --
    compared by the atoms
    themselves, the record's ``held_atom_keys``, never by an index, because a
    deck's copy may list them in another order; ``None`` when they are the
    same atoms or the record keeps no set.

    ``freed`` is the indices of the atoms the relaxation held and this
    structure leaves free: their forces were never balanced, so the
    geometry is not stationary for them.  Empty, this calculation holds
    every atom the relaxation held and more -- a partial Hessian over fewer
    atoms, every one of which the relaxation moved and balanced
    (`engines/vibration.md` § 2.3a)."""
    then = held_atoms_of(struct, rec)
    if then is None:
        return None
    keys_then = rec["held_atom_keys"]
    lines = struct.geometry_lines()
    from ..kind_table import kind
    held_now = {i for i in struct.held_atoms(
                    for_spectrum=kind(calculation).holds_for_spectrum)
                if 0 <= i < len(lines)}
    if sorted(keys_then) == sorted(lines[i] for i in held_now):
        return None
    freed = [i for i in then if i not in held_now]
    return len(keys_then), len(held_now), freed


def same_setting(theirs, mine) -> bool:
    """One recorded setting against the one about to run: a word as typed,
    case aside; a number within round-off; a list of numbers -- the k-point
    grid's counts or offset -- each against its own.  The one comparison
    of a setting, asked by the record check here and by a vibration
    description's notes (`validation.spectra.check_vibration_description`)."""
    if isinstance(theirs, (list, tuple)) or isinstance(mine, (list, tuple)):
        return (isinstance(theirs, (list, tuple))
                and isinstance(mine, (list, tuple))
                and len(theirs) == len(mine)
                and all(same_setting(a, b) for a, b in zip(theirs, mine)))
    if isinstance(theirs, str) or isinstance(mine, str):
        return str(theirs).strip().lower() == str(mine).strip().lower()
    return abs(float(theirs) - float(mine)) <= 1e-9 * max(1.0,
                                                           abs(float(mine)))


def _first_relaxation(calculation: str, engine: str) -> str:
    """What relaxes the structure before the Hessian when the box is
    unticked, in a person's words -- the pair's record (the kind table's
    ``relaxation``): SIESTA's one run, its `relax` phase
    (`engines/vibration-siesta-run.md` § 1); the PySCF deck itself, its Phase 0
    (§ 4.2).  A pair that states none is no pair that relaxes first, and asking
    it is refused, naming the record."""
    from ..kind_table import KindTableError, kind
    words = kind(calculation).on(engine).relaxation
    if not words:
        raise KindTableError(
            f"{kind(calculation).with_article} on {engine} states no "
            f"relaxation -- what relaxes the structure first "
            f"(kind_table.toml)")
    return words


def _held_set_finding(struct: Structure, held: Tuple[int, int, List[int]],
                      *, who: str, here: str, severity: str,
                      tail: str) -> Issue:
    """The one finding a compared held set gives (`engines/vibration.md`
    § 2.3a): an atom the relaxation held left free here -- ``severity``,
    naming the atoms, with ``tail`` -- or every atom it held still held,
    and more: information, the partial Hessian over fewer atoms."""
    then, now, freed = held
    if freed:
        return Issue(
            severity=severity, where="config.already_relaxed",
            message=(f"{who} held {then} atom(s); {here} leaves "
                     f"{struct.atoms_named(freed, limit=6)} of them "
                     f"free.  Their forces were never balanced, so the "
                     f"geometry is not stationary for them." + tail))
    return Issue(
        severity="info", where="config.already_relaxed",
        message=(f"{who} held {then} atom(s); {here} holds {now}: every "
                 f"atom it held, and {now - then} more.  Every atom this "
                 f"calculation moves was free, and balanced, in the "
                 f"relaxation -- a partial Hessian over fewer atoms."))


#: WHAT A DIFFERENT LEVEL OF THEORY DOES to a structure stated relaxed --
#: said after the settings that differ, with what was measured, its numbers
#: and the chapter that holds them (`engines/vibration.md` § 2.2;
#: `science/relaxation-to-spectrum.md` § 4–§ 5; the user, 2026-12-09: "the
#: impact ... should be explained in more details (or refer to a document
#: right on this topic with all the details and numbers").
LEVEL_DIFFERENCE_DOES = (
    "The force constants are the curvature at these coordinates, not where "
    "this calculation's settings would bring them to rest. Estimated from "
    "one gold-benzenedithiol-gold junction's own run (relaxed at 5×5×1 "
    "k-points, 400 Ry and an energy shift of 0.005 Ry; its vibration at "
    "1×1×1, 300 Ry and 0.01 Ry), over the step to rest: overall, the lower "
    "a mode's wavenumber, the larger its relative error. Every mode above "
    "150 cm⁻¹ but one contact mode at 327 cm⁻¹ (−11 %) moves by −3.9 % to "
    "+1.6 % (ring stretches under 1 %, C–H stretches +1.3 to +1.6 %); "
    "the estimate says nothing of the two softest, and the settings' own "
    "effect is not measured (science/relaxation-to-spectrum.md § 4–§ 5).")

#: The unit a force is shown in, the units door's spelling.
_FORCE_UNIT = UNIT_ON_A_PAGE["eV/angstrom"]

def _on_your_word() -> str:
    """THE PERSON'S STATEMENT, standing alone -- said once, wherever nothing
    vouches for it: no record, or one about other coordinates."""
    from ..template import setting_label
    return (f"{setting_label('already_relaxed')} stands on your word, and the run "
            f"measures the forces at the starting geometry.")


def check_relaxation_record(struct: Structure, *, calculation: str,
                            engine: str, already_relaxed: bool,
                            force_tolerance_ev_ang: Optional[float],
                            level: Optional[Mapping[str, Any]] = None
                            ) -> List[Issue]:
    """The structure's own evidence against the person's statement
    (`engines/vibration.md` § 2.2, the record table; `model/parse.md`
    § 5b.1).

    ``info.relaxation`` is what a finished run said about the geometry it
    left; ``info.calculation`` the level of theory its deck stated.  Both
    ride the pair the Results tab exports.  This reads them beside the box
    -- every finding lands on ``config.already_relaxed`` -- and never
    refuses: the record informs the choice, it does not make it.  One
    finding per fact: the record's absence (ticked only), a geometry the
    record does not describe, a different engine or level of theory, the
    largest remaining force against THIS calculation's tolerance, an atom
    the relaxation held that this calculation frees.  Ticked, a
    disagreement is a warning; unticked, the same fact is information,
    because the ladder relaxes regardless.  Holding every atom the
    relaxation held, and more, is no disagreement: an info line says so.
    """
    from ..template import setting_label
    # THE one remedy for a structure stated relaxed that is not stationary
    # here -- the text the SIESTA result's writer and the PySCF deck write too
    # (`vibrational_analysis.nonstationary_remedy`).
    from ..spectra.vibrational_analysis import nonstationary_remedy
    _remedy = nonstationary_remedy(None)
    # WHAT RELAXES IT FIRST, the pair's words -- asked only where said.
    def _first() -> str:
        return _first_relaxation(calculation, engine)
    issues: List[Issue] = []
    where = "config.already_relaxed"
    info = getattr(struct, "info", None) or {}
    rec = info.get("relaxation")
    if not isinstance(rec, dict) or not rec.get("geometry_sha256"):
        # NOTHING VOUCHES FOR THE STATEMENT: a warning, never a refusal (the
        # user, 2026-12-09: "if no such meta data is detected, there should
        # be a warning").
        if already_relaxed:
            issues.append(Issue(
                severity="warn",
                message=(
                    "No relaxation record travels with this structure, so "
                    "nothing shows it was relaxed at this calculation's "
                    "level of theory: " + _on_your_word() + "  A structure "
                    "saved from a finished relaxation on the Results tab "
                    "carries its record."),
                where=where))
        return issues
    disagree = "warn" if already_relaxed else "info"
    disagreed = False           # any fact below that says "not stationary here"
    rec_engine = rec.get("engine")
    # AN EDITED RECORD SAYS WHOSE WORD IT IS (`web/molview.md` § 8.4a; user,
    # 2026-10-03: "we need to allow user to edit it too").  A person may
    # change either record on MolView's Metadata page, which stamps it; its
    # values are then theirs, not what the run measured -- said first, and
    # read as stated below.  Never a refusal, like everything here.
    for name, block in (("relaxation", rec),
                        ("calculation", info.get("calculation"))):
        if isinstance(block, dict) and block.get("edited_by_hand"):
            issues.append(Issue(
                severity="info", where=where,
                message=(f"This structure's {name} record was edited by "
                         f"hand ({block['edited_by_hand']}) -- its values "
                         f"are the person's word, not what the run "
                         f"measured, and are read as such below.")))

    if rec["geometry_sha256"] != struct.geometry_fingerprint():
        issues.append(Issue(
            severity=disagree,
            message=(
                f"This structure carries a relaxation record -- "
                f"{relaxation_record_words(rec)} -- but for a different "
                f"geometry: another frame of that run, or edited since, so it "
                f"does not vouch for these coordinates."
                + ("  " + _on_your_word() if already_relaxed else "")),
            where=where))
        return issues
    # -- the level of theory: the engine, then the recorded contract ------
    if not rec_engine:
        issues.append(Issue(
            severity="info", where=where,
            message=("This structure's relaxation record does not say which "
                     "engine relaxed it, so the level of theory cannot be "
                     "compared with this calculation's.")))
    elif str(rec_engine).lower() != str(engine).lower():
        disagreed = True
        issues.append(Issue(
            severity=disagree,
            message=(
                f"This structure was relaxed on {engine_words(rec_engine)}; "
                f"this is a {engine_words(engine)} calculation -- a different "
                f"level of theory, so "
                f"the geometry is not a stationary point here."
                + ("  " + _remedy if already_relaxed else
                   f"  {_first()} relaxes it at this level "
                   f"first.")),
            where=where))
    else:
        cal = info.get("calculation")
        recorded = (cal.get("contract") if isinstance(cal, dict) else None) or {}
        differing = []
        for key, mine in (level or {}).items():
            theirs = recorded.get(key)
            if theirs is None or mine is None:
                continue
            if not same_setting(theirs, mine):
                differing.append(f"{key}: relaxed with {theirs}, this run {mine}")
        if differing:
            disagreed = True
            issues.append(Issue(
                severity=disagree,
                message=(
                    "This structure was relaxed at a different level of "
                    "theory than this calculation runs (" + "; ".join(differing)
                    + "), so its geometry is not a stationary point here."
                    + ("  " + LEVEL_DIFFERENCE_DOES + "  " + _remedy
                       if already_relaxed else
                       f"  {_first()} relaxes it at this "
                       f"level first.")),
                where=where))
    # -- the held set: an atom the relaxation held, freed here -------------
    held = _held_sets_compared(struct, rec, calculation=calculation)
    if held is not None:
        disagreed = disagreed or bool(held[2])
        issues.append(_held_set_finding(
            struct, held, who="The relaxation", here="this calculation",
            severity=disagree,
            tail=("  " + _remedy if already_relaxed
                  else f"  {_first()} relaxes this set "
                       f"first.")))
    # -- the largest remaining force against THIS calculation's tolerance --
    judged = relaxation_judged_force(rec)
    # THE RECORD'S OWN CLAUSE -- its run named, its target said reached or
    # only aimed at (`parse.contract.relaxation_record_words`).
    who = relaxation_record_words(rec)
    if judged is None:
        issues.append(Issue(severity="info", where=where,
                            message=f"This structure was {who}; the record "
                                    f"carries no final force to judge."))
    elif force_tolerance_ev_ang is None:
        issues.append(Issue(severity="info", where=where,
                            message=f"This structure was {who}; the largest "
                                    f"force left on the atoms it moved is "
                                    f"{force_words(judged)}."))
    elif float(judged) <= float(force_tolerance_ev_ang):
        issues.append(Issue(
            severity="info", where=where,
            # A TOLERANCE THE PERSON TYPED on this form prints as they typed
            # it (``:g``); a measured force by the record's own figure.
            message=(f"This structure was {who}; the largest force left on "
                     f"the atoms it moved is {force_words(judged)}, within "
                     f"this calculation's tolerance of "
                     f"{float(force_tolerance_ev_ang):g} {_FORCE_UNIT}."
                     + ("" if (already_relaxed or disagreed) else
                        "  The record already meets this calculation's "
                        f"criterion: {setting_label('already_relaxed')} may be "
                        "ticked and the relaxation "
                        "skipped."))))
    else:
        issues.append(Issue(
            severity=disagree, where=where,
            message=(f"This structure was {who}, but the largest force left "
                     f"on the atoms it moved is {force_words(judged)}, "
                     f"above this calculation's tolerance of "
                     f"{float(force_tolerance_ev_ang):g} {_FORCE_UNIT}."
                     + ("  The frequencies will be off unless it is relaxed "
                        "further.  " + _remedy if already_relaxed else
                        f"  {_first()} tightens it."))))
    return issues
