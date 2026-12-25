"""Electrode wizard — derive a bulk-lead model from a labeled device.

What this solves (``engines/transport.md`` § 5, invariants I2/I5/I6/I10)
=======================================================

The #1 TranSIESTA footgun is that the device run and the separate
electrode run must share **one geometry + one numerical contract**, yet
the user assembles the electrode by hand and the couplings silently
drift (invariant set § 6.7).  The wizard removes the hand-assembly: it
extracts each lead's *exact* atoms (``L-electrode``, ``R-electrode``) from
the device, and the electrode rung's deck is rendered from that model
(`transport/deck.py`), so the cross-run
invariants hold **by construction**, not by the user remembering to copy
values.

Guaranteed-by-construction invariants
-------------------------------------

* **I2 (pseudos) / I10 (geometry):** the electrode atoms are the device
  electrode-region coordinates + species, copied verbatim.
* **I6 (lateral cell):** the electrode ``a, b`` are the device's own lattice
  vectors, **copied verbatim** -- character and all, so a hexagonal Au(111)
  surface stays hexagonal and the lead tiles the device cross-section.
* **I7 (transverse k):** the electrode's ``(kx, ky)`` and offset are the
  device's -- one shared ``kgrid`` and ``kgrid_displacement``, which every
  rung's k-point mesh reads (``kmesh.mesh_for``, `engines/siesta.md` § 6.1).
* **I1/I3/I4/I5 (XC/MeshCutoff/EnergyShift/basis):** the lead and the
  device render them from the **same catalogue sections**
  (``BASIS_SECTION`` / ``XC_SECTION`` + ``electronic_temperature``), so the
  electronic contract is identical by construction.
* **I9 (electrode kz dense) / I13 (writes ``.TSHS``):** set by the electrode
  rung's deck (`transport/deck.py`).

What the USER must still verify (warned, not guaranteed)
-------------------------------------------------------

* **The bulk z-period.**  A finite slab does not tell us the lead's true
  periodic repeat unambiguously.  We *derive* it as
  ``z_period = z_span + d_interlayer`` (the block's one layer spacing,
  checked rather than averaged) so the
  slab tiles seamlessly under uniform spacing, and **warn** that the user
  must confirm it matches the real bulk lattice (e.g. the layer count is a
  whole stacking period — a multiple of 3 for FCC(111) ABC).
* **Thickness vs the principal layer (I11):** TranSIESTA's own check, at
  the device's start; its stop is said with what it means
  (`siesta_grammar.STOP_MEANINGS`), never judged here.

This is the geometry derivation only; it does NOT run SIESTA or write a
deck.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..cell import (LAYER_TOL_ANG, bulk_z_period, classify_seam,
                    detect_layers, uneven_layers)
from ..issues import Issue
from ..structure import AXIS_KIND_PERIODIC, FROZEN_LABEL, Structure
from ..kmesh import TRANSPORT_AXIS
from .sort import ELECTRODE_LABELS
from .transiesta import _find_electrode_regions

#: Where a seam verdict is filed (`Issue.where`), on the card and in a lead
#: deck's `.validation.txt` alike.
SEAM_WHERE = "lead.seam"


@dataclass
class ElectrodeModel:
    """The derived bulk-lead geometry + the invariants it pins.

    ``positions`` are shifted so the lowest layer sits at z = 0; the
    lateral cell is the *device's* (a, b); ``z_period`` is the proposed
    bulk repeat along the transport axis.
    """

    label: str                       # device region label, e.g. "L-electrode"
    elements: List[str]
    positions: np.ndarray            # (M, 3) Å, shifted to min-z = 0
    lat_a: np.ndarray                # device lateral vector a (3,), Å
    lat_b: np.ndarray                # device lateral vector b (3,), Å
    z_period: float                  # proposed bulk repeat (Å)
    #: The DEVICE's transverse axis kinds, carried so the lead can state its
    #: own periodicity honestly.  A slab electrode tiles the plane and is
    #: `periodic, periodic`; a nanowire or chain lead is vacuum-surrounded
    #: and is `isolated, isolated` -- and `as_structure` must not assert the
    #: first about the second (user, 2026-09-23).
    transverse_kind: Tuple[str, str] = (AXIS_KIND_PERIODIC,
                                        AXIS_KIND_PERIODIC)
    #: What was measured of this lead, each with its weight -- its period
    #: and its seam (:func:`seam_finding`): ``warn`` where the lead may not
    #: be the bulk crystal the self-energy needs, ``info`` otherwise.
    notes: List[Issue] = field(default_factory=list)
    #: WHAT ITS CHECKS SAY OF IT (:func:`extract_electrode_model`): an
    #: atom not held, held by nothing in its relaxation, moved, or layers
    #: unevenly spaced -- each a warning, never a stop (the user,
    #: 2026-11-18), carried into the composition's record so every prep
    #: says it (`compose.junction_said`).
    said: Tuple[str, ...] = ()

    def as_structure(self) -> Structure:
        """The lead as an ordinary :class:`~molbuilder.structure.Structure`,
        carrying its own cell.

        **Not a conversion into something new — a restatement.** These atoms
        came out of the cited junction by their region label
        (:func:`extract_electrode_model`): same atoms, same relaxation, a
        subset selected rather than a geometry derived from elsewhere. That
        is the point of the one-file design — *"all the structure and facts
        involved in the calculation are consistently constructed"* (user,
        2026-09-16).

        What it buys is that the framework's seam can stay what it is. A deck
        describes a structure, `spec_for(struct, config, …)` takes one, and an
        electrode rung describes **this** structure while the device rung
        describes the junction. Without it the seam would have to grow an
        argument for a composite kind, and four other callers would carry a
        parameter they never use.

        The cell is the lead's own, and its two halves come from different
        places ON PURPOSE (`engines/transport.md` § 6.2):

        * ``lat_a``/``lat_b`` are the device's lattice vectors **copied** --
          I6, and a computed transverse box would sever the crystal;
        * the third vector is the bulk repeat **computed** from the layer
          spacing, because a finite slab cannot state its own period.  It is
          the one number a person is asked to verify (§ 7.1).

        So "derived" is not the suspicious word here; *fabricated from atom
        extents* is.

        WHAT THIS DELIBERATELY DOES NOT CARRY.  Only elements, positions,
        title, cell and ``axis_kind`` are stated, so a lead reaches the
        renderer with no ``regions``, no ``annotations``, no ``info`` and no
        identity columns.  The partition is right to drop -- a bulk lead has
        no lead/bridge/buffer division to state, and the electrode deck emits
        no ``%block TS.Elec``.  The other three are not carried either: a
        lead's deck and its gate read none of them (measured 2026-11-04), and
        a junction's record does not describe a lead.
        """
        cell = np.array([self.lat_a, self.lat_b,
                         [0.0, 0.0, float(self.z_period)]], dtype=float)
        # STATED AT CONSTRUCTION, not assigned afterwards: a field write
        # skips `__post_init__`, so the cell would go unchecked and the
        # periodicity unsettled.
        #
        # THE TRANSPORT AXIS IS THE ONE A LEAD CHANGES.  The device is OPEN
        # along transport -- the leads enter as self-energies -- and the lead
        # is not: it is genuinely periodic there, and that difference is the
        # whole reason the lead is computed separately.
        #
        # ACROSS the wire it is whatever the device is, and asserting
        # `periodic` there was wrong for a real case.  A slab electrode tiles
        # the plane; a NANOWIRE OR CHAIN lead is vacuum-surrounded, so a
        # device of `isolated, isolated, transport` yields a lead of
        # `isolated, isolated, periodic` (user, 2026-09-23).
        #
        # The lead's k-point mesh reads these kinds (`kmesh.mesh_for`,
        # `engines/siesta.md` § 6.1): a transverse count above 1 on an
        # isolated axis is warned, and the transport axis is the lead's own,
        # `electrode_kz`.
        return Structure(
            elements=list(self.elements),
            positions=np.asarray(self.positions, dtype=float).copy(),
            title=f"bulk lead ({self.label})",
            cell=cell,
            axis_kind=(self.transverse_kind[0], self.transverse_kind[1],
                       AXIS_KIND_PERIODIC))


# --------------------------------------------------------------------- #
#  Geometry derivation                                                  #
# --------------------------------------------------------------------- #


#: How far a frozen atom may sit from where the relaxation started
#: before the constraint is judged broken (``engines/transport.md`` § 3).
#: A constrained relaxation reproduces its fixed atoms to writing
#: precision; this absorbs the .XV's Angstrom/Bohr round trip.
FROZEN_TOL_ANG = 1e-3


def seam_finding(pos, cell) -> Issue:
    """What this lead's periodic boundary does to the crystal, measured --
    ``info`` where it continues the crystal, ``warn`` where it does not or
    cannot be told.  THE ONE RULE AND ITS WORDS, asked by the lead's model
    (the Transport card) and by the lead rung's settings gate (prep's
    report and the deck's `.validation.txt`,
    `validation.transport.validate_transport_kind`).

    A lead tiles along z, so its top layer meets its own bottom layer one
    cell up.  Whether that seam continues the crystal is a layer-COUNT
    question: (111) stacks ABC, so only a multiple of three continues;
    four layers puts the image's first layer back on the same sites
    (`eclipsed`, a head-on contact at the interlayer distance instead of
    the nearest-neighbour one) and five gives a mirror `twin`.
    `junction-cell.md` § 3.1.

    Reported, never refused -- the rule `blueprints/transport.py` states
    for the electrode orientation.  A faulted seam is wrong for a bulk
    lead and the person is the one who knows whether they meant it.
    """
    cell = np.asarray(cell, dtype=float).reshape(3, 3)
    try:
        v = classify_seam(pos, cell)
    except Exception as exc:                       # noqa: BLE001
        return Issue("warn", f"the periodic seam could not be classified "
                             f"({exc}); the lead's tiling is UNCHECKED",
                     where=SEAM_WHERE)
    n_layers = len(detect_layers(pos[:, TRANSPORT_AXIS], LAYER_TOL_ANG))
    if n_layers < 3:
        # TWO LAYERS CANNOT SAY.  A,B is fcc and hcp alike -- the block
        # carries only two registries, so ABAB and ABC agree on every
        # layer it has and the tiling picks one without the block having
        # chosen.  `classify_seam` answers `continues, period 2` here for
        # any plane, which is right for (100)/(110) and wrong for (111),
        # and nothing on the lead path knows which plane it is.  So the
        # limit is stated rather than a verdict asserted.
        plural = "layer" if n_layers == 1 else "layers"
        return Issue("warn", f"the periodic seam is UNDETERMINED: a block of "
                f"{n_layers} {plural} carries fewer stacking registries "
                f"than one period, so it cannot say which crystal it "
                f"tiles into -- ABAB and ABC agree on everything it "
                f"contains, which on fcc(111) is the difference between "
                f"gold and hcp.  A lead that states its own stacking is "
                f"at least one whole period thick (3 layers for (111)).",
                where=SEAM_WHERE)
    if v.verdict == "continues":
        per = (f" (stacking period {v.period} "
               f"layer{'' if v.period == 1 else 's'})" if v.period else "")
        return Issue("info", f"the periodic seam continues the crystal{per}: "
                             f"the layer one cell up sits where the stacking "
                             f"says it should, {v.gap:.3f} Å from the top "
                             f"layer.", where=SEAM_WHERE)
    return Issue("warn", f"the periodic seam is {v.verdict} — "
                         f"{v.message}.  This lead is what TranSIESTA turns "
                         f"into the self-energy, so a faulted seam is a "
                         f"faulted bulk Hamiltonian.  Not refused: you may "
                         f"mean it.",
                 where=SEAM_WHERE)


def _spacing_or_refuse(layer_z, label: str, outer: int):
    """:func:`cell.bulk_z_period` at the lead's ``outer`` end, with the
    lead's name on the refusal.

    The rule is `cell`'s; the label is this lead's, and `cell` has no
    way to know it.  Without it a two-lead junction of one element gives
    no way to tell which end to re-label.
    """
    try:
        return bulk_z_period(layer_z, outer)
    except ValueError as exc:
        raise ValueError(f"the {label} lead: {exc}") from exc


def _outer_end(device: Structure, idxs) -> int:
    """Which end of a lead is its bulk side -- the one farthest from the
    rest of the junction -- as :func:`cell.bulk_z_period` takes it: 0 the
    lowest pair of layers, where the rest lies above (the left lead), -1
    the highest.  Measured from the structure, never from the lead's
    name."""
    z = np.asarray(device.positions, dtype=float)[:, TRANSPORT_AXIS]
    rest = sorted(set(range(len(z))) - set(idxs))
    if not rest:
        return 0
    return 0 if float(z[rest].mean()) > float(z[list(idxs)].mean()) else -1


def _lead_findings(
    device: Structure,
    label: str,
    idxs,
    prior_positions: Optional[np.ndarray],
    held_by_relaxation: Optional[Sequence[int]] = None,
) -> List[str]:
    """Whether the lead is frozen, and stayed where it was -- what is not,
    in words: each a warning, never a stop (the user, 2026-11-18: "None of
    these things should stop any calculation being constructed or being
    run").

    Split out so :func:`extract_electrode_model` reads as *check, then
    build* rather than interleaving the two.  An unfrozen block is told
    that alone: whether it moved is noise there, and freezing is the fix
    for both.  Raises only where the comparison cannot be made: a starting
    geometry of another atom count.
    """
    said: List[str] = []
    from ..kind_table import kind
    frozen = set(device.held_atoms(
        for_spectrum=kind("transport").holds_for_spectrum))
    loose = [i for i in idxs if i not in frozen]
    if loose:
        return [
            f"{len(loose)} atom(s) of the {label} lead are NOT FROZEN: "
            f"{device.atoms_named(loose, limit=6)}.  The calculation takes "
            f"the lead as the bulk metal on its side, and these atoms were "
            f"free while the rest relaxed, so the lead it computes may not "
            f"be the bulk.  Add them to the {FROZEN_LABEL} region on the "
            f"Molbuilder tab, then relax the junction again and cite that "
            f"relaxation -- freezing them now does not undo what the "
            f"earlier relaxation did to them."]

    # HELD BY THE RELAXATION TOO, when its record says which atoms it held:
    # the label is the person's to change, the record is what the relaxation
    # did (`engines/transport.md` § 1.1, Step 0).  In the user order, each atom
    # here named there through the device's own answer (`map_to_user_index`).
    if held_by_relaxation is not None:
        held = set(int(i) for i in held_by_relaxation)
        free_then = [i for i, j in zip(idxs, device.map_to_user_index(idxs))
                     if j not in held]
        if free_then:
            said.append(
                f"{len(free_then)} atom(s) of the {label} lead were NOT "
                f"FROZEN in the relaxation this geometry comes from, as its "
                f"record says: {device.atoms_named(free_then, limit=6)}.  "
                f"The calculation takes the lead as the bulk metal on its "
                f"side, so the lead it computes may not be the bulk.  "
                f"Freeze every lead atom, then relax the junction again and "
                f"cite that relaxation -- freezing them now does not undo "
                f"what that relaxation did to them.")
            return said

    if prior_positions is None:
        return said
    prior = np.asarray(prior_positions, dtype=float)
    now = np.asarray(device.positions, dtype=float)
    if prior.shape != now.shape:
        raise ValueError(
            f"cannot check {label!r} against the geometry the relaxation "
            f"started from: {len(prior)} atoms there, {len(now)} here")
    # THE START IS IN THE USER ORDER: each atom here is compared with itself
    # there, named through the device's own answer (`map_to_user_index`).
    moved = [(i, float(np.linalg.norm(now[i] - prior[j])))
             for i, j in zip(idxs, device.map_to_user_index(idxs))]
    moved = [(i, d) for i, d in moved if d > FROZEN_TOL_ANG]
    if moved:
        shown = "; ".join(
            f"{device.atoms_named([i])} moved {d:.4f} A"
            for i, d in moved[:6])
        more = f" and {len(moved) - 6} more" if len(moved) > 6 else ""
        said.append(
            f"{len(moved)} atom(s) of the {label} lead MOVED during the "
            f"cited relaxation: {shown}{more}.  The calculation takes the "
            f"lead as the bulk metal on its side, so the lead it computes is "
            f"the moved one, not the bulk.  Relax the junction again with "
            f"the lead atoms frozen, or correct which atoms are labelled as "
            f"the lead.")
    return said


def extract_electrode_model(
    device: Structure,
    label: str,
    *,
    prior_positions: Optional[np.ndarray] = None,
    held_by_relaxation: Optional[Sequence[int]] = None,
) -> ElectrodeModel:
    """Build an :class:`ElectrodeModel` for one lead, ``L-electrode`` or
    ``R-electrode`` — and say what is not a bulk lead about it.

    The lateral cell is the **device's** (a, b) — so the lead tiles the
    device cross-section (I6).  The z-period is derived from the layer
    spacing.

    **This is the one place a lead is judged.**  Three questions, in the
    order their answers depend on one another, each answer that is not a
    bulk lead said in :attr:`ElectrodeModel.said`, naming what to do --
    a warning, never a stop (the user, 2026-11-18):

    1. **Declared frozen** -- every atom of the region is in
       ``frozen_atoms`` (``engines/transport.md`` § 4: the lead atoms
       are frozen bulk by construction) -- and, when
       *held_by_relaxation* is given, held by the relaxation that left the
       geometry: the atoms its record held, in the user order
       (`parse.contract.held_atoms_of`).
    2. **Actually unmoved**, when *prior_positions* is given -- the
       geometry the relaxation started from, in the user order
       (`model/atom-index.md` § 4.2, I1), each atom of this structure compared
       with itself there (``Structure.map_to_user_index``).  Form B has none
       and passes on 1 alone, which is why 1 exists separately.
    3. **Evenly spaced** -- :func:`cell.uneven_layers`; the lead is
       built on its first spacing (:func:`cell.bulk_z_period`).

    1 before 2 because its answer is the fix for both; 1 and 2 before 3
    because the spacings of a block that moved describe nothing.  Raises
    ``ValueError`` only where no lead can be built -- a region that is not
    an electrode, one atomic layer -- which `compose` turns into a
    ``ComposeError`` verbatim.  Atoms are named in the user order
    (``Structure.atoms_named``).
    """
    electrodes = {lab: idxs
                  for lab, _name, idxs in _find_electrode_regions(device)}
    if label not in electrodes:
        raise ValueError(
            f"region {label!r} is not an electrode region; found "
            f"{sorted(electrodes) or 'none'} "
            f"(the leads are {' and '.join(ELECTRODE_LABELS)})")
    idxs = sorted(electrodes[label])

    said = _lead_findings(device, label, idxs, prior_positions,
                          held_by_relaxation)

    pos = np.asarray(device.positions, dtype=float)[idxs]
    elems = [device.elements[i] for i in idxs]

    # Lateral cell from the DEVICE (not the electrode's own extent) so
    # the lead tiles the device cross-section exactly (I6): its REAL
    # lattice vectors, a hexagonal Au(111) surface kept -- a junction
    # always states its cell (the citation door refuses one that does not,
    # `engines/transport.md` § 2a.9).
    dc = np.asarray(device.cell, dtype=float)
    lat_a, lat_b = (dc[ax].copy() for ax in range(3) if ax != TRANSPORT_AXIS)

    # Shift so the lowest layer is at z = 0 (clean periodic cell).
    z = pos[:, TRANSPORT_AXIS]
    layer_z = detect_layers(z, LAYER_TOL_ANG)
    pos = pos.copy()
    if layer_z:
        pos[:, TRANSPORT_AXIS] -= float(min(layer_z))
    layer_z = [lz - float(min(layer_z)) for lz in layer_z] if layer_z else []

    notes: List[Issue] = []
    zper, d_inter, n_layers = _spacing_or_refuse(
        layer_z, label, _outer_end(device, idxs))
    # ...THE SPACINGS of a block that did not stay put describe nothing.
    uneven = None if said else uneven_layers(layer_z)
    if uneven is not None:
        said.append(f"the {label} lead: {uneven}")
    z_span = float(layer_z[-1] - layer_z[0])
    notes.append(Issue(
        "info", f"z-period derived from {n_layers} layers: their span "
                f"({z_span:.3f} Å) + the layer spacing ({d_inter:.3f} Å) "
                f"= {zper:.3f} Å.",
        where="lead.period"))
    notes.append(seam_finding(pos, [lat_a, lat_b, [0.0, 0.0, float(zper)]]))


    # THE DEVICE'S OWN ANSWER, not a guess: the lead tiles the same
    # cross-section, so it is periodic across the wire exactly when the
    # device is (`engines/transport.md` § 5, I6).
    dev_kind = tuple(device.axis_kind)
    return ElectrodeModel(
        label=label, elements=elems, positions=pos, lat_a=lat_a, lat_b=lat_b,
        transverse_kind=(dev_kind[0], dev_kind[1]), z_period=zper,
        notes=notes, said=tuple(said))


__all__ = [
    "ElectrodeModel",
    "FROZEN_TOL_ANG",
    "SEAM_WHERE",
    "extract_electrode_model",
    "seam_finding",
]
