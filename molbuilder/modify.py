"""Structure-modification helpers for the Modify tab.

Public surface (all pure functions; each returns a new ``Structure``):

    delete_atoms(struct, indices)              -> Structure
    add_atom(struct, element, anchor_index, offset, *,
             atom_name=None, residue_name="MOD", residue_id=None)
                                                -> Structure
    orient_along_axis(struct, anchor_indices, axis="z", *,
                      angle=0.0, center="midpoint")
                                                -> Structure
    rotate_around_axis(struct, axis="z", angle=0.0, *, center="origin")
                                                -> Structure
    add_slab(struct, element, plane, size, *, start_registry=0,
             start_z=0.0, grow="+z", sequence="ABC",
             orthogonal=False, offset=(0.0, 0.0),
                             lattice_constant=None)
                                                -> Structure

Every function preserves the per-atom metadata (``atom_names``,
``residue_ids``, ``residue_names``, ``chain_ids``) -- new atoms get
sensible defaults (atom_name = element symbol, a new residue id, residue
name "ELC" for electrode atoms, chain "A").  None of the functions mutate
their input.

Used by:
    * ``molbuilder modify`` CLI subcommand (in ``cli.py``)
    * ``/api/modify/op`` web endpoint (Modify tab in the Build UI)
    * Direct Python users building nanojunction geometries
      (Au-thiol-Au and similar) for transport-DFT runs.

Geometry conventions for the nanojunction workflow:

    * After ``orient_along_axis(struct, [a0, a1], "z")`` the atom at
      ``a0`` sits at the origin and ``a1`` is on +z.  This is the
      DFT-transport convention -- z is the transport direction; the
      two electrodes extend along ±z.
    * ``add_slab`` places from ABSOLUTE coordinates -- a stated
      ``start_z``, a growth direction and a starting registry -- and reads
      no selection at all.  **It is the only slab builder**; the CLI's
      ``--electrode`` is a convenience expressed over it.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import cell as _cell, data_dir
from .atom_permutation import checked_indices
from .persist import read_object
from .structure import AXIS_KIND_PERIODIC, AXIS_KIND_TRANSPORT, Structure


# --------------------------------------------------------------------- #
#  Atom-level edits                                                     #
# --------------------------------------------------------------------- #


def delete_atoms(struct: Structure, indices: Sequence[int]) -> Structure:
    """A person's deletion: :meth:`Structure.without`, and the record marked.

    Indices may be in any order; duplicates are tolerated, and one naming no
    atom changes nothing.
    """
    out = struct.without(indices)
    # AN EDIT OUTDATES THE RECORD, it does not erase it
    # (`model/structure.md` § 2.2a; the same mark
    # `molview/model.js` sets on every `applyOp`).
    if out.n_atoms != struct.n_atoms:
        out.mark_contract_outdated()
    return out


def add_atom(
    struct: Structure,
    element: str,
    anchor_index: Optional[int],
    offset: Sequence[float],
    *,
    atom_name: Optional[str] = None,
    residue_name: str = "MOD",
    residue_id: Optional[int] = None,
) -> Structure:
    """Return a new ``Structure`` with one atom appended.

    The new atom's position is ``struct.positions[anchor_index] + offset``,
    or ``offset`` itself when ``anchor_index`` is ``None`` -- the offset is
    then measured from the world origin, the same origin ``add_slab`` and
    ``translate`` already place against.

    By default a fresh residue id is allocated (:func:`_fresh_residue_id`)
    so the added atom isn't lumped into the anchor's residue -- handy
    when the user wants to delete just-added atoms in one shot, and
    matches the way molbuilder treats added thiol caps / explicit
    hydrogens.  Pass ``residue_id`` explicitly to land the new atom in
    a specific residue (SP-E) -- e.g. building a polyatomic side-chain
    cap (-COOH = 4 atoms) where all four atoms share one residue id:

        s = add_atom(s, "C", anchor_index=ag, offset=(1.5, 0, 0))
        rid = s.residue_ids[-1]
        s = add_atom(s, "O", anchor_index=s.n_atoms - 1,
                     offset=(0.6, 1.0, 0), residue_id=rid)
        s = add_atom(s, "O", anchor_index=s.n_atoms - 2,
                     offset=(0.6, -1.0, 0), residue_id=rid)
        s = add_atom(s, "H", anchor_index=s.n_atoms - 1,
                     offset=(0.6, -1.0, 0), residue_id=rid)

    Parameters
    ----------
    struct
        The structure to extend.
    element
        Chemical symbol of the new atom ("H", "Au", ...).
    anchor_index
        Atom whose position the offset is measured from, or ``None`` to
        measure from the WORLD ORIGIN.  ``None`` is what "nothing is
        selected" means, and it is the only way to put the first atom on an
        empty canvas: with no atoms there is no index that could be passed,
        so requiring one would make a structure of one atom unbuildable from
        here (user, 2026-09-07).  The origin is the same reference ``add_slab``
        measures its placement from, so the two agree about where (0, 0, 0)
        is.
    offset
        ``(dx, dy, dz)`` in Angstroms.
    atom_name
        PDB-style atom name; default = ``element``.
    residue_name
        Residue name for the new atom; default ``"MOD"``.
    residue_id
        If provided, place the new atom in this existing residue.
        Default ``None`` -> allocate a fresh residue id.
    """
    if anchor_index is not None:
        # THE ONE BOUNDS CHECK (`atom_permutation.checked_indices`): a stale
        # index refused by name, never wrapped round by numpy.
        anchor_index = checked_indices([anchor_index], struct.n_atoms,
                                       what="anchor index")[0]
    # THE GATE.  A file is authoritative and is not second-guessed; this is
    # the other side of that rule -- we are CREATING an atom, so the label is
    # checked here, once, while the user is still looking at the field.
    #
    # The label must NAME an element; it need not BE one.  "Au1" is kept
    # exactly as written (a deliberate second gold species), "Xx" is refused,
    # and "au" is refused WITH the correction rather than silently applied:
    # case-folding is what turns "CA" into calcium, so the answer is a
    # question, not a guess.
    from .chemistry import resolve_element
    element = str(element).strip()
    try:
        resolve_element(element)
    except KeyError as exc:
        raise ValueError(
            f"{exc.args[0]}  Expected a periodic-table symbol like 'H', 'C' "
            f"or 'Au', or a species label built on one like 'Au1'"
        ) from exc
    offset_arr = np.asarray(offset, dtype=float).reshape(3)
    # ADVISORY-NOT-ENFORCING (validation contract): a (near-)zero offset places
    # the new atom on top of the anchor.  We do NOT block it -- close / coincident
    # atoms are ``validate_geometry``'s ``geometry.min_distance`` finding, said
    # by the settings check before a run and enforced by the GENERATION gate
    # (``report(validate(...))`` in the SIESTA/PySCF emitters) at emit time.
    # So the user can build an intermediate structure and fix it later.
    # Only genuinely-invalid input (a non-element symbol, above) is rejected here.
    # NO ANCHOR MEANS THE ORIGIN, and the origin is a point, not a stand-in
    # for an atom -- so the two facts an anchor would have supplied are taken
    # from the Structure's own defaults rather than from atom 0.  Chain "A" is
    # what `Structure` fills an unspecified chain column with (structure.py),
    # so an origin-anchored atom is indistinguishable from one the constructor
    # made, which is the point: nothing downstream learns it had no anchor.
    base = (struct.positions[anchor_index] if anchor_index is not None
            else np.zeros(3, dtype=float))
    new_chain = (struct.chain_ids[anchor_index] if anchor_index is not None
                 else "A")
    new_pos = base + offset_arr
    new_residue_id = (_fresh_residue_id(struct) if residue_id is None
                      else int(residue_id))
    # New atom inherits a fresh index (= old n_atoms) and is NOT frozen
    # by default + NOT a member of any region.  Existing frozen_atoms +
    # region indices carry through unchanged: their atom-index space
    # only grows at the high end, so no remap needed.  JOINED BY THE ONE
    # MERGE (`Structure.concat`, `model/structure.md` § 2.2b), every residue id kept; the
    # structure's lattice, labels, channels and record its own.
    atom = Structure(elements=[element], positions=new_pos[None, :],
                     atom_names=[atom_name or element],
                     residue_ids=[new_residue_id],
                     residue_names=[residue_name], chain_ids=[new_chain])
    out = Structure.concat([struct, atom], renumber_residues=False,
                           title=struct.title)
    # AN EDIT OUTDATES THE RECORD, it does not erase it
    # (`model/structure.md` § 2.2a; the same mark
    # `molview/model.js` sets on every `applyOp`).
    out.mark_contract_outdated()
    return out


# --------------------------------------------------------------------- #
#  Whole-structure orientation                                          #
# --------------------------------------------------------------------- #


#: THE WORDS each orientation op takes -- the axes it turns about or lays a
#: pair along, and where each puts the structure after -- one home, read by
#: the ops' checks and the command line's choices; the Modify routes pass
#: the words through to the ops.
AXES = ("x", "y", "z")
ORIENT_CENTERS = ("first", "midpoint", "none")
ROTATE_CENTERS = ("origin", "centroid")


def _one_of(name: str, value, allowed) -> None:
    """Refuse ``value`` unless it is one of ``allowed``, naming them."""
    if value not in allowed:
        raise ValueError(f"{name} must be one of "
                         f"{', '.join(repr(a) for a in allowed)}; "
                         f"got {value!r}")


def _rotation_matrix_from_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the 3x3 rotation that takes unit vector ``a`` to unit ``b``
    (Rodrigues' formula).  Both inputs must be unit-length and 3-D.

    Handles the antiparallel edge case (a = -b) by rotating 180 degrees
    around any axis perpendicular to ``a``.
    """
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-12:
        # a and b are already aligned.
        return np.eye(3)
    if c < -1.0 + 1e-12:
        # Antiparallel: rotate 180 around any axis perp to a.
        # Pick the axis whose dot with a is smallest, project out a.
        helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, helper)
        axis /= np.linalg.norm(axis)
        # 180-degree rotation around `axis` via Rodrigues with theta=pi:
        #   R = 2*outer(axis, axis) - I
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    vx = np.array([
        [    0, -v[2],  v[1]],
        [ v[2],     0, -v[0]],
        [-v[1],  v[0],     0],
    ])
    return np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))


def _moved_subset(struct: Structure, R, t, indices: Sequence[int]) -> Structure:
    """A copy of ``struct`` with ONLY ``indices`` mapped by ``x -> x @ Rᵀ + t``.

    THE BOX IS NOT TOUCHED -- nor is it by :meth:`Structure.affine`, the
    whole-structure path: moving atoms only moves atoms (user, 2026-09-25).
    The two paths differ in WHICH atoms move, and in the pivot a rotation
    turns about.

    Labels and channels are index-keyed and the index space is UNCHANGED here
    (no atom is added or removed), so they carry through untouched: the atom at
    index i before is the atom at index i after.
    """
    keep = sorted(set(checked_indices(indices, struct.n_atoms)))
    pos = struct.positions.copy()
    if keep:
        pos[keep] = pos[keep] @ np.asarray(R, dtype=float).T + np.asarray(t, dtype=float)
    # THROUGH `replace`, which refuses a frame set: moving atoms in one would
    # make its frames disagree (`model/structure.md` § 2.2e).
    out = struct.replace(positions=pos)
    # AN EDIT OUTDATES THE RECORD, it does not erase it
    # (`model/structure.md` § 2.2a; the same mark
    # `molview/model.js` sets on every `applyOp`).
    out.mark_contract_outdated()
    return out


def translate(struct: Structure, vec: Sequence[float], *,
              indices: "Sequence[int] | None" = None) -> Structure:
    """Translate ``struct`` by ``vec`` (Angstrom).

    With ``indices``, ONLY those atoms move; without, every atom does
    (``Structure.translated`` -> ``affine``).  The box stays where it is either
    way: moving atoms only moves atoms (user, 2026-09-25).
    """
    vec = np.asarray(vec, dtype=float).reshape(3)
    if indices is None:
        return struct.translated(vec)
    return _moved_subset(struct, np.eye(3), vec, indices)


def orient_along_axis(
    struct: Structure,
    anchor_indices: Tuple[int, int],
    axis: str = "z",
    *,
    angle: float = 0.0,
    center: str = "midpoint",
) -> Structure:
    """Return a new ``Structure`` rotated so the vector from the first
    anchor atom to the second forms angle ``angle`` (degrees) with the
    given target axis.

    Parameters
    ----------
    anchor_indices
        ``(a0, a1)`` -- two distinct atom indices.  The vector
        ``positions[a1] - positions[a0]`` is rotated to point at angle
        ``angle`` from the +``axis`` direction.
    axis
        Target axis: "x", "y", or "z" (default).
    angle
        Tilt angle in **degrees** between the anchor pair vector and
        the target axis after rotation.  Default ``0.0`` puts the
        anchor pair exactly along the target axis (the canonical
        molecular-junction case).  Non-zero values tilt the molecule
        by that many degrees in a fixed default plane:

          * ``axis="z"`` -> tilt happens in the **xz-plane** (anchor
            pair vector becomes ``(sin θ * d, 0, cos θ * d)``);
          * ``axis="x"`` -> tilt in the **xy-plane**
            (``(cos θ * d, sin θ * d, 0)``);
          * ``axis="y"`` -> tilt in the **yz-plane**
            (``(0, cos θ * d, sin θ * d)``).

        For any other tilt direction, follow this call with
        :func:`rotate_around_axis` to spin the tilted molecule around
        the target axis.
    center
        How to translate the structure after rotation:

        * ``"midpoint"`` (default): place the midpoint of ``a0`` and
          ``a1`` at the origin.
        * ``"first"``: place ``a0`` at the origin.  The anchor pair
          extends from origin to ``(angle-rotated unit vector) * |d|``.
        * ``"none"``: leave translation unchanged after rotation; only
          rotate.  Use when the caller will translate explicitly.
    """
    _one_of("axis", axis, AXES)
    _one_of("center", center, ORIENT_CENTERS)
    a0, a1 = checked_indices(list(anchor_indices)[:2], struct.n_atoms,
                             what="anchor index")
    if a0 == a1:
        raise ValueError("anchor_indices must be two distinct atom indices")

    p0 = struct.positions[a0]
    p1 = struct.positions[a1]
    direction = p1 - p0
    length = np.linalg.norm(direction)
    if length < 1e-9:
        raise ValueError(
            "anchor atoms are coincident; cannot define an orientation axis"
        )

    # Build the target unit vector, accounting for the requested tilt.
    theta_rad = np.radians(float(angle))
    sin_t, cos_t = np.sin(theta_rad), np.cos(theta_rad)
    if axis == "z":
        target = np.array([sin_t, 0.0, cos_t])
    elif axis == "x":
        target = np.array([cos_t, sin_t, 0.0])
    else:  # axis == "y"
        target = np.array([0.0, cos_t, sin_t])

    R = _rotation_matrix_from_a_to_b(direction, target)
    # The post-rotation recentre is a translation of the ROTATED frame: for "first"
    # the rotated anchor a0 lands at the origin; for "midpoint" the rotated anchor
    # midpoint does.  Express the whole op as the affine ``x -> x @ Rᵀ + t``.
    if center == "first":
        t = -(struct.positions[a0] @ R.T)
    elif center == "midpoint":
        t = -0.5 * ((struct.positions[a0] + struct.positions[a1]) @ R.T)
    else:  # "none"
        t = np.zeros(3)
    # orient is ALWAYS a whole-structure rotation (the anchors only DEFINE the
    # rotation; every atom moves), through the ONE affine primitive -- which moves
    # the atoms and leaves the box alone (user, 2026-09-25: "moving atoms only
    # moves atoms").  (A partial-selection edit never reaches orient: its role is
    # "anchor", so applyOp always takes the whole-structure path.)
    return struct.affine(R, t)


def rotate_around_axis(
    struct: Structure,
    axis: str = "z",
    angle: float = 0.0,
    *,
    center: str = "origin",
    indices: "Sequence[int] | None" = None,
) -> Structure:
    """Rotate every atom by ``angle`` degrees around the named axis.

    Useful after :func:`orient_along_axis` to spin a tilted molecule
    around the transport axis to a different azimuth -- e.g. to tilt
    the molecule in the yz-plane instead of the default xz-plane.

    Parameters
    ----------
    axis
        Rotation axis: "x", "y", or "z" (default).
    angle
        Rotation angle in **degrees**.  Right-hand rule (positive
        angle = counter-clockwise when looking down the axis from +
        toward origin).  Default ``0.0`` is a no-op.
    center
        Pivot point for the rotation:

        * ``"origin"`` (default) -- the rotation axis passes through
          the world origin.  This is non-commutative with
          ``add_atom`` / ``translate`` ops that leave the molecule
          off-origin: the molecule then swings on a wide arc rather
          than rotating in place.  Use when you want a global
          coordinate-system rotation (e.g. immediately after
          ``orient_along_axis(center="midpoint")`` which already
          placed the anchor pair at the origin).
        * ``"centroid"`` -- the rotation axis passes through the
          atom-coordinate mean.  The molecule rotates in place
          regardless of its current global position.  Use for the
          typical "spin this molecule by N degrees" intent.
    """
    _one_of("axis", axis, AXES)
    _one_of("center", center, ROTATE_CENTERS)
    theta_rad = np.radians(float(angle))
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    if axis == "z":
        R = np.array([[ c, -s, 0.0],
                      [ s,  c, 0.0],
                      [0.0, 0.0, 1.0]])
    elif axis == "x":
        R = np.array([[1.0, 0.0, 0.0],
                      [0.0,  c,  -s],
                      [0.0,  s,   c]])
    else:  # y
        R = np.array([[ c, 0.0,  s],
                      [0.0, 1.0, 0.0],
                      [-s, 0.0,  c]])
    # Rotation about a pivot p is the affine ``x -> (x - p) @ Rᵀ + p`` = ``x @ Rᵀ + t``
    # with ``t = p - p @ Rᵀ``.
    #
    # WHOLE STRUCTURE: routed through ``Structure.affine``, which moves the
    # atoms and leaves the box alone (user, 2026-09-25: "moving atoms only
    # moves atoms").
    #
    # A SUBSET: only those atoms turn, and the box stays.  The pivot is the
    # SELECTION's centroid, because "spin this piece in place" is what a partial
    # rotate means.
    if indices is not None:
        # THE ONE BOUNDS CHECK before the pivot reads the atoms: a stale index
        # refused by name, never an IndexError deep in numpy.
        subset = sorted(set(checked_indices(indices, struct.n_atoms)))
        pivot = (struct.positions[subset].mean(axis=0) if center == "centroid"
                 else np.zeros(3))
        return _moved_subset(struct, R, pivot - pivot @ R.T, subset)
    if center == "centroid":
        pivot = struct.positions.mean(axis=0)
        t = pivot - pivot @ R.T
    else:  # origin
        t = np.zeros(3)
    return struct.affine(R, t)


# --------------------------------------------------------------------- #
#  Crystal electrode layers                                             #
# --------------------------------------------------------------------- #


# Supported FCC metals for electrode construction.
#
# The actual lattice-constant values live in ``molbuilder/data/fcc_lattice.json``
# (with the citation chain in ``molbuilder/data/README.md``) -- the package's
# one table, read where it is first needed: two literature references a
# reviewer checks against their sources without reading code.
#
# The list is **deliberately closed** to the canonical metal-electrode
# materials used in single-molecule junction / NEGF transport DFT work.
# An open list would silently accept non-FCC elements (e.g. Fe / Cr would
# get geometrically nonsensical "FCC" slabs) -- by restricting at the API
# boundary we make the wrong-symmetry case a clear ``ValueError`` instead.
#
# Future-extension note: when a BCC / HCP electrode is needed, add a
# parallel data file (``bcc_lattice.json`` / ``hcp_lattice.json``) and a
# sibling ``add_slab_bcc`` / ``..._hcp`` function rather than
# overloading this one.  Same closed-list rule applies.


#: WHICH WAY A SLAB GROWS from its start, and which way its registry cycle
#: is walked along that direction -- `add_slab`'s words, the Slab panel's
#: choices (`/api/modify/meta`), the first of each its default.  Listed in
#: step: the forward walk `ABC` with a slab growing up (`+z`), the backward
#: `ACB` with one growing down -- as the command line's electrodes pair them
#: (`cli._WALK_ALONG_GROWTH`, `science/junction-cell.md` § 3.2).
SLAB_GROWS = ("+z", "-z")
SLAB_SEQUENCES = ("ABC", "ACB")

#: THE TABLE'S REFERENCE COLUMNS, one home: the word a request names one by,
#: the column of `fcc_lattice.json` it reads, and the word a note shows --
#: read by the spacings route, the lattice notes and the Slab panel's choices
#: (`/api/modify/meta`).  THE FIRST IS THE DEFAULT: the constant `add_slab`
#: builds with when none is stated, and the reference the panel starts on.
LATTICE_REFERENCES = (("experimental", "a_experimental", "experimental"),
                      ("pbe", "a_pbe", "PBE"))


def load_fcc_lattice_full() -> dict:
    """Load the full FCC lattice-constant table from ``fcc_lattice.json``.

    Each metal carries ``a_experimental`` (Wyckoff 1963) and ``a_pbe``
    (Zhang et al. 2018) -- the two LITERATURE references, which is what a
    shared table is for (`data/README.md`).

    Returns the metals dict directly: ``{symbol: {a_experimental: float,
    a_pbe: float, name: str, system: str}}``.

    A lattice constant measured in the user's own SIESTA+PSML setup belongs
    to ONE optimization run, not to a table every project shares, so it is
    read from that run's result instead (``POST
    /api/modify/lattice-from-run``).

    The table is the package's own (`molbuilder.data_dir`, A10: one place,
    never a search), read through `persist`'s one record reader.  One that
    does not read is refused with its path.
    """
    path = data_dir() / "fcc_lattice.json"
    try:
        data = read_object(path)
    except (ValueError, OSError) as exc:
        raise RuntimeError(
            f"failed to read FCC lattice table at {path!s}: {exc}") from exc
    if "metals" not in data:
        raise RuntimeError(
            f"FCC lattice table at {path!s} missing required 'metals' key")
    fmt = data.get("_format", "")
    if "v3" not in fmt:
        raise RuntimeError(
            f"FCC lattice table at {path!s} is not v3 (got {fmt!r}).  Each "
            f"metal carries "
            f"{' and '.join(c for _, c, _ in LATTICE_REFERENCES)}.")
    metals: dict = {}
    for sym, entry in data["metals"].items():
        try:
            # EACH REFERENCE COLUMN the one list names (`LATTICE_REFERENCES`).
            refs = {column: float(entry[column])
                    for _, column, _ in LATTICE_REFERENCES}
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"FCC lattice entry {sym!r} in {path!s} is malformed: {exc}"
            ) from exc
        metals[sym] = {
            **refs,
            "name":           entry.get("name", sym),
            "system":         entry.get("system", "fcc"),
        }
    if not metals:
        raise RuntimeError(f"FCC lattice table at {path!s} contains zero "
                           f"entries")
    return metals


@lru_cache(maxsize=1)
def contact_distances() -> Tuple[Tuple[str, str, float], ...]:
    """THE MEASURED METAL-TO-ANCHOR CONTACT DISTANCES -- the package's one
    table (``contact_distance.json``, each value's source in its own
    ``_sources``), read once: ``(metal, anchor, d)`` per metal, ``d``
    in Å, in the table's order.  A reference a two-atom measurement on the
    MolView panel is read against, never a default (`web/molview.md`
    § 11.6): served beside every structure
    (`web/blueprints/_shared.structure_answer`).  A table that does not
    read is refused with its path."""
    path = data_dir() / "contact_distance.json"
    try:
        data = read_object(path)
    except (ValueError, OSError) as exc:
        raise RuntimeError(
            f"failed to read the contact-distance table at {path!s}: "
            f"{exc}") from exc
    try:
        return tuple((str(metal), str(entry["anchor"]), float(entry["d"]))
                     for metal, entry in data["metals"].items())
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise RuntimeError(
            f"the contact-distance table at {path!s} is malformed: "
            f"{exc}") from exc


def _load_fcc_lattice() -> dict:
    """``{symbol: a}`` at the default reference, the first of
    `LATTICE_REFERENCES` -- what `add_slab` builds with when no constant is
    stated.  Callers that pick a reference read ``load_fcc_lattice_full``
    (the web meta endpoint does).
    """
    column = LATTICE_REFERENCES[0][1]        # the default reference
    full = load_fcc_lattice_full()
    return {sym: entry[column] for sym, entry in full.items()}


def fcc_elements() -> Tuple[str, ...]:
    """THE FCC ELECTRODE METALS the slab builder makes -- the lattice
    table's (``fcc_lattice.json``), read when asked, never at module import
    (SP-C): a metal is supported by having its constants there, so the
    page's list, the builder and the spacing route ask one table."""
    return tuple(load_fcc_lattice_full())

#: THE FCC SURFACES the slab builder makes: the planes the stacking table
#: knows, in its order (`cell.STACKING_PERIOD`, the one plane table;
#: `science/junction-cell.md` § 5).
SUPPORTED_FCC_PLANES: Tuple[str, ...] = tuple(_cell.STACKING_PERIOD)

#: Which values of ``orthogonal`` each fcc surface can actually be built with
#: (science/junction-cell.md § 2b).
#:
#: ASE implements a non-orthogonal cell for fcc(111) only; asking for one on
#: (100) or (110) raises ``NotImplementedError``.  So the flag is a real
#: choice on ONE surface, and a UI that offers it as a free checkbox on all
#: three would let the user pick a combination that cannot exist (unchecked
#: is the one setting a (100) slab cannot be built with).
#:
#: What is NOT here: fcc(111)'s orthogonal cell additionally needs an even
#: ``n``.  That depends on the size rather than the surface, so it stays
#: passed through to ASE and surfaced verbatim (`_build_ase_slab`) instead of
#: being restated -- one door per fact.
#:
#: Hardcoded, with a guard:
#: ``tests/test_fcc_cell_shapes.py`` builds every combination and asserts ASE
#: agrees, so this cannot drift from the library it describes.
FCC_ORTHOGONAL_CHOICES: Dict[str, Tuple[bool, ...]] = {
    "100": (True,),
    "110": (True,),
    "111": (False, True),
}

# Lattice-constant table is loaded lazily on first call to
# :func:`_get_fcc_lattice` and cached for the rest of the process.
# Lazy loading lets ``import molbuilder.modify`` succeed even when the
# data file is missing -- only operations that actually need a lattice
# constant (``add_slab``) surface the error, and only
# at the moment they need it.
_FCC_LATTICE_A_CACHE: Optional[dict] = None


def _get_fcc_lattice() -> dict:
    """Return the FCC lattice-constant dict, loading on first call."""
    global _FCC_LATTICE_A_CACHE
    if _FCC_LATTICE_A_CACHE is None:
        _FCC_LATTICE_A_CACHE = _load_fcc_lattice()
    return _FCC_LATTICE_A_CACHE


def _check_fcc_element(element: str) -> None:
    """Raise ``ValueError`` if the requested element is not one the lattice
    table holds (:func:`fcc_elements`), which the page's list shows too.
    """
    supported = fcc_elements()
    if element not in supported:
        raise ValueError(
            f"unsupported electrode element {element!r}; "
            f"supported FCC metals are: "
            f"{', '.join(supported)}.  "
            f"The builder is fcc-only: a bcc or hcp metal has a different "
            f"stacking period and registry, so it is a second set of seam "
            f"rules rather than a table entry"
            f"."
        )


def _ase_slab_builder(plane: str):
    """Resolve plane string to ASE's slab builder.  Imported lazily so
    `import molbuilder.modify` doesn't pull ASE for callers that only
    use ``delete_atoms`` / ``add_atom`` / ``orient_along_axis``.

    The builders are the canonical, well-tested ASE functions for FCC
    surfaces; we lean on them rather than re-implementing the lattice
    geometry (principle #8 in ``docs/design.md``: "Don't reinvent
    wheels").
    """
    import ase.build
    if plane not in SUPPORTED_FCC_PLANES:
        raise ValueError(
            f"unsupported crystal plane {plane!r}; expected one of "
            f"{', '.join(repr(p) for p in SUPPORTED_FCC_PLANES)}")
    return getattr(ase.build, f"fcc{plane}")


def _build_ase_slab(element: str, plane: str, size: Tuple[int, int, int],
                    orthogonal: bool, a: float):
    """Call ASE's ``fcc<plane>`` builder and pass through any
    error message verbatim, prefixed with our operation context.

    ASE's own messages already explain the constraint clearly
    (e.g. *"Can't make orthorhombic cell with size=(3, 3, 1).
    Second number in size must be even"*); we just add the molbuilder
    context (which element / plane / orthogonal mode triggered it)
    and re-raise as ``ValueError`` so callers can display the message
    inline as a hint.

    See ``science/junction-cell.md`` § 2b for the per-(plane, orthogonal)
    compatibility table (``FCC_ORTHOGONAL_CHOICES`` above) -- determined
    empirically, but enforced by passing through to ASE rather than
    re-implementing the rules.  The size-dependent half of the constraint
    (fcc(111) orthogonal needs an even ``n``) is deliberately NOT in that
    table and reaches the user only through this pass-through.
    """
    builder = _ase_slab_builder(plane)
    try:
        return builder(element, size=size, orthogonal=orthogonal, a=a)
    except (ValueError, AssertionError, NotImplementedError) as exc:
        raise ValueError(
            f"ASE rejected the {element} fcc({plane}) slab with "
            f"size={size}, orthogonal={orthogonal}: {exc}.  "
            f"Adjust (m, n) to satisfy ASE's constraint, or flip "
            f"the orthogonal switch."
        ) from exc


# --------------------------------------------------------------------- #
#  The slab builder                                                     #
# --------------------------------------------------------------------- #


def _fresh_residue_id(struct: Structure) -> int:
    """The residue id after every one the structure holds: what an appended
    atom or slab is numbered by, the one rule both ask."""
    return (max(struct.residue_ids) if struct.residue_ids else 0) + 1


def _finish_slab(struct, metal_pos, element, full):
    """Append placed metal atoms and capture the box they imply.

    Its own function, because what it does (the metadata, the cell, its
    origin, the axis kinds) is a different question from WHERE the slab
    goes.  **`c` is measured and set, never invented** (``junction-cell.md``
    § 6).
    """
    # Assemble metadata for the new metal atoms.
    n_new = metal_pos.shape[0]
    new_residue_id = _fresh_residue_id(struct)

    # Capture the electrode's cell (structure-periodicity.md § 5).  In-plane (x,y) = the ASE slab's lattice (rows 0,1; hexagonal for
    # fcc(111)).  axis_kind = (periodic, periodic, transport): the transport z is
    # electrode-matched, never tiled/k-sampled.  Overwrites any prior cell -- the
    # electrode defines the junction's in-plane periodicity.  Skipped if the z
    # extent is degenerate (would make a singular cell); the caller can set one.
    #
    # z is the atoms' extent, VERBATIM -- see the block below, which is the
    # live rule (`junction-cell.md` § 6: `c` is measured and set, never
    # invented).  The interlayer padding belongs to the LEAD, not to this
    # box, and lives in `transport.wizard.extract_electrode_model`; nothing
    # here derives a z-period.
    all_pos = np.vstack([struct.positions, metal_pos])
    z_extent = float(all_pos[:, 2].max() - all_pos[:, 2].min())
    slab_cell = np.asarray(full.get_cell(), dtype=float)
    elc_cell = None
    elc_axis_kind = None
    if z_extent > 1e-6:
        # `c` IS THE ATOMS' EXTENT, VERBATIM (`junction-cell.md` § 6).
        z_len = z_extent
        elc_cell = np.array([
            [slab_cell[0, 0], slab_cell[0, 1], 0.0],
            [slab_cell[1, 0], slab_cell[1, 1], 0.0],
            [0.0, 0.0, z_len],
        ], dtype=float)
        elc_axis_kind = (AXIS_KIND_PERIODIC, AXIS_KIND_PERIODIC,
                         AXIS_KIND_TRANSPORT)
        # NO CORNER IS STATED: where the box sits is the engine offset's, and
        # the rule centres the atoms in it (model/structure-periodicity.md
        # § 6.0).

    # New electrode atoms are appended at indices [old_n, old_n + n_new).
    # Existing frozen_atoms + region indices carry through unchanged; the
    # new electrode atoms are NOT auto-frozen and NOT auto-tagged with a
    # region label (callers who want either can post-process the result).
    # THE NON-ATOM FACTS COME FROM THE ONE SEAM, and the three this op
    # genuinely decides are stated after it.  Hand-listing them would drop
    # `vacuum` -- the padding the person typed, which § 6.1 clause 1 calls
    # truth and which is what "Use default" restores -- and every field
    # added to `Structure` later.
    #
    # THE BOX IS STATED AS A WHOLE.  When the layers come out coplanar there
    # is no z extent to capture (above), so this op has no cell to give -- and
    # a periodicity carried from the source would then be a periodic axis with
    # no lattice, which `resolve_cell()` refuses outright.  One decision: the
    # captured box, or no box at all.
    # A NEW BOX DROPS A STATED OFFSET: it was stated against the old one.
    captured = ({"cell": elc_cell,
                 "engine_offset": None,
                 "axis_kind": elc_axis_kind}
                if elc_cell is not None else
                {"cell": None, "engine_offset": None, "axis_kind": None})
    # JOINED BY THE ONE MERGE (`Structure.concat`, `model/structure.md` § 2.2b), every
    # residue id kept, then the box this op decides laid on.
    slab = Structure(elements=[element] * n_new, positions=metal_pos,
                     atom_names=[element] * n_new,
                     residue_ids=[new_residue_id] * n_new,
                     residue_names=["ELC"] * n_new, chain_ids=["A"] * n_new)
    out = Structure.concat([struct, slab], renumber_residues=False,
                           title=struct.title).replace(**captured)
    # AN EDIT OUTDATES THE RECORD, it does not erase it
    # (`model/structure.md` § 2.2a; the same mark
    # `molview/model.js` sets on every `applyOp`).
    out.mark_contract_outdated()
    return out


def add_slab(
    struct: Structure,
    element: str,
    plane: str,
    size: Tuple[int, int, int],
    *,
    start_registry: int = 0,
    start_z: float = 0.0,
    grow: str = SLAB_GROWS[0],
    sequence: str = SLAB_SEQUENCES[0],
    orthogonal: bool = False,
    offset: Tuple[float, float] = (0.0, 0.0),
    lattice_constant: Optional[float] = None,
) -> Structure:
    """Append ONE fcc slab, placed absolutely (redesign plan § 3).

    Everything is stated; nothing is inferred from a selection.  ``offset``
    and ``start_z`` are measured from the WORLD ORIGIN -- the origin of the
    3-D window's own coordinate system -- so the same numbers place the same
    slab whatever is currently picked.

    Parameters
    ----------
    start_registry
        Which stacking registry the layer AT ``start_z`` sits on, as an
        index: 0=A, 1=B, 2=C.  Taken modulo the surface's period
        (``cell.STACKING_PERIOD``), so (100) and (110) have two choices and
        (111) three -- *"if available"* falls out of the period rather than
        needing a table.
    start_z
        The z of that starting layer, in Angstrom, absolute.
    grow
        ``"+z"`` or ``"-z"`` -- which way the remaining layers go from the
        starting one.
    sequence
        THE ORDER THE REGISTRIES ARE VISITED, READ ALONG ``grow``.  ``"ABC"``
        walks the cycle forwards from ``start_registry`` -- starting at A the
        layers laid down are A, B, C, A...; starting at B they are B, C, A.
        ``"ACB"`` walks it backwards: A, C, B, A.

        Named for the cycle, not for the letters that come out: the start
        registry says where the walk begins and this says which way it turns,
        so the two together read as one sentence and neither has to know what
        the other picked.

        **Both are real fcc**: the lattice is centrosymmetric, so either walk
        is a perfectly good crystal.  They differ only where two slabs MEET
        -- grown apart from A, the pair ``ACB``/``ABC`` gives
        ``...B C A | A B C...`` and ``ABC``/``ABC`` gives ``...C B A | A B C...``.

        On a surface whose stacking period is 2 -- (100) and (110) -- the two
        walks are the SAME sequence (backwards and forwards agree modulo 2),
        so the choice has no effect there and the panel does not offer it.

    What it deliberately does NOT take
    ----------------------------------
    ``center_indices`` (placement is absolute), ``contact_distance`` (the
    starting z is given outright), ``side`` (``grow`` says it, and says it
    without mirroring by accident), and ``gap`` (there is no pair -- one
    slab per call, so nothing has to guess where the other one goes).
    """
    m, n, n_layers = (int(v) for v in size)
    if n_layers <= 0:
        return struct.copy()
    # A SLAB IS AT LEAST 2 x 2 SURFACE CELLS.  A one-wide cell puts whatever
    # sits on the surface in contact with its OWN periodic image at the
    # nearest-neighbour spacing, so nothing placed on it is isolated: an
    # adsorbate binds to a row of copies of itself, and a transport bridge
    # couples to its images across the cell rather than through the junction.
    # There is no geometry a 1 x 1 slab models correctly, so it is refused
    # here rather than warned about later.
    if m < 2 or n < 2:
        raise ValueError(
            f"a slab is at least 2 x 2 surface cells; got {m} x {n}.  A "
            f"one-wide cell puts anything on the surface in contact with its "
            f"own periodic image at the nearest-neighbour spacing -- an "
            f"adsorbate would bind to a row of copies of itself, and a "
            f"transport bridge would couple to its images across the cell "
            f"instead of through the junction.  Raise m and n to 2 or more "
            f"(and further until the thing you are placing stops feeling "
            f"its neighbours).")
    if grow not in SLAB_GROWS:
        raise ValueError(f"grow must be {' or '.join(map(repr, SLAB_GROWS))}; "
                         f"got {grow!r}")
    if sequence not in SLAB_SEQUENCES:
        raise ValueError(
            f"sequence must be {' or '.join(map(repr, SLAB_SEQUENCES))}; "
            f"got {sequence!r}")
    _check_fcc_element(element)
    # THE PLANE IS CHECKED BEFORE THE REGISTRY: the lookup below is by the
    # table's own keys, so an unknown plane is refused here first, by name,
    # with the planes it can be (`_ase_slab_builder`).
    _ase_slab_builder(plane)
    a = (lattice_constant if lattice_constant is not None
         else _get_fcc_lattice()[element])

    period = _cell.STACKING_PERIOD[plane]      # the planes are its keys
    k0 = int(start_registry) % period

    # BUILD TALL, TRIM, THEN MOVE AS ONE PIECE (user, 2026-08-30: "you can
    # create a super set that has more layers, trim it as needed, and offset
    # precisely with mirroring as needed").
    #
    # THE REGISTRY IS WHICH SLICE YOU TAKE, and nothing moves sideways at all.
    # Superset layer j already sits on registry j mod period -- ASE put it
    # there -- so choosing where the window starts chooses the registry, and
    # the result is a CONTIGUOUS SLICE OF A REAL CRYSTAL by construction.
    #
    # Moving atoms laterally instead rests on a false premise: that there is
    # one lateral "step" from one layer to the next.  There is not.  Measured on ASE's own untouched Au(111) slab,
    # consecutive layer centroids walk by three DIFFERENT vectors repeating
    # with period 3 -- [-1.4418, 0.8324], [0, -1.6648], [1.4418, 0.8324] --
    # because each layer is wrapped into the cell.  Any single "step" is one
    # of three, and shifting by it lands a finite patch a lattice vector away
    # from where it was meant to be.  Trimming asks the question that has an
    # answer.
    tall = n_layers + period - 1
    full = _build_ase_slab(element, plane, (m, n, tall), orthogonal, a)
    all_pos = np.asarray(full.positions, dtype=float)
    # THE LAYERS BY THE ONE RULE (`cell.detect_layers`, `science/junction-cell.md` § 5): a
    # layer's z wobbling by round-off is one layer, not two.
    zs = _cell.detect_layers(all_pos[:, 2])

    # WHICH LAYER LANDS ON `start_z`, and therefore which window of the
    # superset carries the registry the caller asked for.
    #
    # ASE stacks the superset with the registry increasing upward, so a
    # FORWARD walk reads the window bottom-up and its first layer is the
    # window's BOTTOM; a BACKWARD walk reads it top-down and starts at its
    # TOP.  `grow` does not appear here at all -- which way the slab extends
    # in the world is a rigid placement, applied below.
    if sequence == "ACB":
        first = (k0 - n_layers + 1) % period
    else:
        first = k0
    keep_z = zs[first:first + n_layers]
    if len(keep_z) < n_layers:                      # pragma: no cover - guarded by `tall`
        raise RuntimeError(
            f"a {tall}-layer slab could not supply {n_layers} layers from "
            f"registry {k0}; this is a builder bug, not a bad request")
    lo = keep_z[0] - _cell.LAYER_TOL_ANG
    hi = keep_z[-1] + _cell.LAYER_TOL_ANG
    metal_pos = all_pos[(all_pos[:, 2] >= lo) & (all_pos[:, 2] <= hi)].copy()

    # EVERYTHING FROM HERE IS RIGID -- it acts on the whole slice, never on a
    # layer.  A rigid motion of a crystal is a crystal, so the class of bug
    # that per-layer editing invites is unreachable rather than guarded.
    z_rel = metal_pos[:, 2] - metal_pos[:, 2].min()
    # HOW FAR EACH ATOM SITS FROM THE STARTING LAYER, measured along the walk.
    # The starting layer is the window's bottom for a forward walk and its top
    # for a backward one -- the same choice `first` made above, read the same
    # way -- so this is one subtraction rather than a branch per direction.
    from_start = z_rel if sequence == "ABC" else (z_rel.max() - z_rel)
    # AND WHICH SIDE OF `start_z` THAT DISTANCE FALLS ON.  This is the whole
    # of what `grow` does: a rigid reflection of an already-correct stack, so
    # the layer order cannot be disturbed by the placement.
    metal_pos[:, 2] = (start_z + from_start if grow == "+z"
                       else start_z - from_start)

    # PLACEMENT IS ABSOLUTE, and the reference is THE SUPERSET'S centroid --
    # not the slice's.
    #
    # THE SLICE'S CENTROID IS REGISTRY-DEPENDENT, and using it would silently
    # cancel part of the registry the caller asked for.  Layer j's lateral
    # offset repeats with the stacking period, so the mean over a window of L
    # layers is independent of where the window starts ONLY when L is a whole
    # number of periods.  At any other L the correction differs per registry:
    # measured on Au(111), a 4-layer slab at registry B sat 1.249 A from the
    # registry-A one where the true step is a/sqrt(6) = 1.665 A -- off-lattice,
    # and past SEAM_STEP_TOL_ANG, so `classify_seam` calls the pair `unknown`.
    #
    # The superset is the same slab for every registry, so its centroid is a
    # constant: `offset` means one thing, and two registries differ by exactly
    # the lattice step between them.  `tall` is at least one full period, so
    # this reference is itself period-averaged rather than arbitrary.
    metal_pos[:, :2] += np.asarray(offset, dtype=float) \
        - all_pos[:, :2].mean(axis=0)

    # NO PADDING.  `c` IS MEASURED AND SET, NEVER INVENTED
    # (`junction-cell.md` § 6).
    #
    # What the builder knows, it sets: `a` and `b` are the crystal's own
    # in-plane vectors, straight from the slab ASE built.  What it does not
    # know, it leaves: `c` comes out as the atoms' extent, which is a
    # COLLISION until a person sets it on the Cell page.  That is deliberate
    # -- the missing step is visible where it is taken, and `classify_seam`
    # names it on every build rather than a builder guessing.
    return _finish_slab(struct, metal_pos, element, full)


# --------------------------------------------------------------------- #
#  Appending one structure into another                                 #
# --------------------------------------------------------------------- #


def append_structure(
    struct: Structure,
    addition: Structure,
    *,
    center: bool = True,
) -> "tuple[Structure, List[str]]":
    """Return ``struct`` with ``addition``'s atoms added, and what to say about it.

    THE OPEN STRUCTURE IS THE ONE BEING BUILT IN.  A generator's result adds
    to what is on the canvas instead of replacing it, and so does a file the
    person loads with *Add*, so a session can be assembled piece by piece
    (user, 2026-09-07).  A load answered *Clear* replaces the view and does not
    come here (`web/tabs.md` § 2, *Creating a structure*).

    ``center``
        Put ``addition``'s centroid on the world origin before adding it.  The
        origin is where every other absolute placement in this module measures
        from -- ``add_slab``'s ``start_z`` and ``offset``, ``add_atom``'s
        anchorless offset -- so a fragment arrives somewhere stated rather than
        wherever its file happened to put it.

    Returns ``(structure, notes)``.  The notes are sentences for the user about
    what the merge decided, not diagnostics: an empty list means there was
    nothing to decide.

    What it does about the three collisions
    ---------------------------------------
    **Atom indices** -- ``Structure.concat`` already re-indexes regions and the
    annotation channels and renumbers residues, so none of that is redone here.

    **Label names** -- there is nothing to reconcile in a label's CONTENTS: a
    label names a set of atoms, the two structures' atoms are disjoint, and
    `concat` already offsets the incoming indices, so a shared name simply ends
    up naming both sets.  The question is only whether a shared name SHOULD.
    For a name a person or a generator chose it should not -- two fragments both
    called ``benzene#`` stop being separately selectable, which is the whole
    use of the label -- so the incoming one is numbered (``benzene#2``).

    The two held labels (:data:`structure._HELD_LABELS`, ``frozen_atoms`` and
    ``frozen_for_spectrum``) are the exception, and the reason is the NAME
    rather than the atoms: each is reserved, meaning something downstream acts
    on that exact spelling (the SIESTA ``%block Geometry.Constraints``
    emitter, the PySCF freeze list, and what they mean, one rule,
    :meth:`Structure.held_atoms`).
    Numbering one to ``frozen_atoms2`` would leave the incoming atoms carrying
    a label nothing recognises -- silently unfrozen.  The rule and the rename
    are the structure module's (:meth:`Structure.labels_apart_from`); this
    door says what it renamed.

    **An engine's order** -- an addition whose atoms are in an engine's
    order (it carries its order record) is put back in the user order first, and said
    (`model/overview.md` § 2.2a).

    **A stated origin** -- centring the incoming structure reframes its
    coordinates, so an offset it states (an engine's 0, an origin its author
    assigned) is dropped first, and said (plan § 5q D9).

    **The cell and the rest of the non-atom block** --
    `model/structure.md` § 2.2b, applied by `Structure.concat`.  The canvas
    keeps its box when it HAS one, and when it does not the fragment's is
    adopted: a lattice is the one thing a fragment can supply that a
    cell-less canvas genuinely lacks.  `axis_kind`, `vacuum` and `info` come
    from the canvas either way.  When both state a cell the addition's is
    dropped, and that is said rather than passed over, because a dropped
    lattice is otherwise invisible -- and so is the addition's record: each
    entry of its `info` (a saved pair's calculation, its relaxation) is named
    as not carried, and each of its `customized` rows.
    """
    notes: List[str] = []
    if addition.n_atoms == 0:
        return struct.copy(), notes

    # THE ADDITION IN THE USER ORDER (`model/overview.md` § 2.2a): one in an
    # engine's order is restored before it joins, since a merge joins
    # structures in the user order (`Structure.concat`) -- and said.
    incoming, said = addition.in_user_order("the added structure")
    if said:
        notes.append(said)
    if center and incoming.n_atoms:
        incoming = incoming.translated(
            -np.asarray(incoming.positions, dtype=float).mean(axis=0))
        # THE CENTRING REFRAMED ITS COORDINATES, so an offset it stated no
        # longer describes them (a Results export states the engine's 0):
        # dropped, and the box centres on the joined atoms -- said, because a
        # dropped origin is otherwise invisible (plan § 5q D9).
        if incoming.engine_offset is not None:
            incoming = incoming.replace(engine_offset=None)
            notes.append(
                "the incoming structure's stated origin was dropped: centring "
                "it moved its atoms, so the box is centred on them "
                "(Automatic)")

    # RENAMED BEFORE THE CONCAT, not after: `concat` unions by name, so a name
    # that is going to be distinct has to be distinct by the time it gets
    # there -- by the structure module's rule, the held labels kept as they
    # are spelled (`Structure.labels_apart_from`).
    incoming, renamed = incoming.labels_apart_from(struct.labels())
    for label, fresh in renamed.items():
        notes.append(f"the incoming {label!r} was added as {fresh!r} -- this "
                     f"structure already had one")

    if addition.cell is not None and struct.cell is not None:
        notes.append(
            "the added structure's own cell was not adopted -- this "
            "structure's cell is unchanged")
    if addition.info:
        notes.append(
            "the added structure's record was not carried ("
            + ", ".join(sorted(addition.info))
            + ") -- this structure's own is kept; to open the file with its "
            "record, load it and answer Clear")
    # ITS NAMED VALUES, the same way (§ 2.2b's `customized` row): a row about
    # one structure is not true of the merge, so the canvas's are kept.
    dropped_rows = sorted({row["name"] for row in addition.customized_rows()}
                          | {row["name"] for row in
                             addition.customized_rows(frame=0)})
    if dropped_rows:
        notes.append(
            "the added structure's named values were not carried ("
            + ", ".join(dropped_rows) + ") -- this structure's own are kept")

    out = Structure.concat([struct, incoming], title=struct.title or "")
    # AN EDIT OUTDATES THE RECORD, it does not erase it
    # (`model/structure.md` § 2.2a; the same mark
    # `molview/model.js` sets on every `applyOp`).
    out.mark_contract_outdated()
    return out, notes


__all__ = [
    "append_structure",
    "delete_atoms",
    "add_atom",
    "orient_along_axis",
    "rotate_around_axis",
    "fcc_elements",
    "SUPPORTED_FCC_PLANES",
    "FCC_ORTHOGONAL_CHOICES",
]
