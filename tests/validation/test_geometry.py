"""Tests for molbuilder.validation.geometry.

Per docs/process/testing.md (test layout mirrors source
layout).
"""

from __future__ import annotations

import numpy as np
import pytest

from molbuilder.config.siesta import SiestaConfig
from molbuilder.structure import Structure
from molbuilder.validation import validate, validate_geometry
from ._helpers import _vacuum_cell




# --------------------------------------------------------------------- #
#  Geometry: min atom-atom distance                                     #
# --------------------------------------------------------------------- #


def test_atoms_closer_than_any_bond_are_said():
    """Closer than 0.7 Å -- shorter than any real bond -- is said, however
    close, naming the two atoms, and never stops a calculation (the user,
    2026-11-18: "None of these things should stop any calculation being
    constructed or being run"): what the engine makes of it is the
    engine's.  Two atoms 0.1 Å apart, on top of each other."""
    s = Structure(
        elements=["O", "H"],
        positions=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
    )
    issues = validate(s, SiestaConfig(), calculation="optimization", stated=frozenset())
    said = [i for i in issues if i.where == "geometry.min_distance"]
    assert [i.severity for i in said] == ["warn"], said
    assert "0.100" in said[0].message, said
    assert "atom indices 0 (O), 1 (H)" in said[0].message, said


def test_min_distance_normal_bonds_no_issue(water_structure):
    """Real water (O-H ~0.957 Å) must not flag any geometry issue."""
    issues = validate(water_structure, SiestaConfig(), calculation="optimization", stated=frozenset())
    geo = [i for i in issues if i.where == "geometry.min_distance"]
    assert geo == []



# --------------------------------------------------------------------- #
#  H/heavy ratio: a reference number, never a verdict                   #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("elements, said", [
    (["O", "H", "H"], "H/heavy non-metal atoms: 2/1 = 2.00"),
    # Counted BY ELEMENT: labelled hydrogens are hydrogens (A1.12 -- the
    # raw labels read labelled methane as 0/5).
    (["C1", "H1", "H2", "H3", "H4"], "H/heavy non-metal atoms: 4/1 = 4.00"),
    # Against the NON-METALS only: a junction's gold is no part of the
    # organic reference (benzenedithiol on gold, 4 H on C6S2 -- not 4/10).
    (["Au", "Au", "S", "C", "C", "C", "C", "C", "C", "S", "H", "H", "H", "H"],
     "H/heavy non-metal atoms: 4/8 = 0.50"),
    # ...and a structure with no non-metal heavy atom -- a gold lead -- has
    # no organic part, so no note (the 2026-10-11 walk: a lead read 0/75).
    (["Au", "Au", "Au"], None),
])
def test_the_h_ratio_is_a_reference_note_counted_by_element(elements, said):
    """`science/overview.md` § 4: the ratio is said at `info` against the
    heavy NON-METAL atoms -- the organic part its reference range is about
    -- on every structure that has one; whether hydrogens are missing is the
    scientist's to judge (the user, 2026-10-11).

    MUTATIONS THIS MUST FAIL AGAINST: counting raw labels (`e == "H"`);
    counting a metal's atoms; a note on a structure with no organic part;
    the note at any other severity."""
    pos = np.array([[i * 1.2, 0.0, 0.0] for i in range(len(elements))])
    s = Structure(elements=elements, positions=pos)
    notes = [i for i in validate(s, SiestaConfig(), calculation="optimization", stated=frozenset())
             if i.where == "geometry.h_ratio"]
    assert [(i.severity, i.message.split(" (")[0]) for i in notes] == (
        [("info", said)] if said else []), notes




def test_polymer_orientation_normal_chain_no_warn():
    """A clean 4-mer DNA chain with 5'->3' residue ordering must not
    trip the orientation validator."""
    from support import tooling
    tooling.needs_backend("threedna")
    from molbuilder.nucleic import build_dna
    s = build_dna("ATGC", backend="threedna")
    issues = validate(s, SiestaConfig(), calculation="optimization", stated=frozenset())
    assert [i for i in issues if i.where == "polymer.orientation"] == []



def test_polymer_orientation_reversed_listing_warns():
    """If a backend (or a user-loaded PDB) lists residues 3'->5', the
    structural 5' end (no incoming O3'-P link) won't match
    residue_ids[0], so the validator must warn.

    Build a normal chain, then flip residue_ids so the highest-numbered
    residue ends up at index 0.  Atom positions stay the same -- only
    the ID listing is reversed."""
    from support import tooling
    tooling.needs_backend("threedna")
    from molbuilder.nucleic import build_dna
    s = build_dna("ATGC", backend="threedna")
    rid_max = max(s.residue_ids)
    rid_min = min(s.residue_ids)
    # Map r -> (rid_max + rid_min - r) so 1->4, 2->3, 3->2, 4->1.
    flipped = [rid_max + rid_min - r for r in s.residue_ids]
    s_rev = type(s)(
        elements=list(s.elements), positions=s.positions.copy(),
        atom_names=list(s.atom_names), residue_ids=flipped,
        residue_names=list(s.residue_names),
        chain_ids=list(s.chain_ids), title=s.title,
    )
    issues = validate(s_rev, SiestaConfig(), calculation="optimization", stated=frozenset())
    orient = [i for i in issues if i.where == "polymer.orientation"]
    assert len(orient) == 1, (
        f"expected one orientation warn, got: {orient}"
    )
    assert orient[0].severity == "warn"



def _strand_with_link(link_ang):
    """3DNA's ATGC with residue 3's P moved, with the strand after it, to
    ``link_ang`` Å from residue 2's O3'."""
    from support import tooling
    tooling.needs_backend("threedna")
    from molbuilder.nucleic import build_dna
    s = build_dna("ATGC", backend="threedna")
    p = next(i for i in range(s.n_atoms)
             if s.residue_ids[i] == 3 and s.atom_names[i] == "P")
    o3 = next(i for i in range(s.n_atoms)
              if s.residue_ids[i] == 2 and s.atom_names[i] == "O3'")
    along = s.positions[p] - s.positions[o3]
    d = float(np.linalg.norm(along))
    moved = s.positions.copy()
    after = [i for i in range(s.n_atoms) if s.residue_ids[i] >= 3]
    moved[after] += along / d * (link_ang - d)
    return type(s)(elements=list(s.elements), positions=moved,
                   atom_names=list(s.atom_names),
                   residue_ids=list(s.residue_ids),
                   residue_names=list(s.residue_names),
                   chain_ids=list(s.chain_ids))


@pytest.mark.parametrize("link_ang, linked", [(1.9, True), (2.3, False)],
                         ids=["bonded, longer than a builder makes",
                              "beyond the bond rule"])
def test_a_link_the_bond_rule_bonds_is_a_link(link_ang, linked):
    """`engines/builders.md` § 2 (the user, 2026-12-04: "Two questions, two
    words"): a strand's P-O3' link moved to ``link_ang`` -- linked when the
    bond rule bonds them (P-O within 2.08 Å), so a single strand holds one
    5' end and the orientation check is silent; beyond it, a second 5' end,
    warned.  THE SILENT FAILURE: a P-O3' link the charge rules bond read as
    a break in the strand."""
    orient = [i for i in validate(_strand_with_link(link_ang), SiestaConfig(),
                                  calculation="optimization", stated=frozenset())
              if i.where == "polymer.orientation"]
    assert len(orient) == (0 if linked else 1), orient


@pytest.mark.parametrize("link_ang, words", [
    (1.9, "1.90 A, stretched past what a builder makes (<= 1.8 A)"),
    (2.3, "2.30 A, stretched past what a builder makes (<= 1.8 A) and "
          "beyond a bond (P-O within 2.08 A)"),
], ids=["bonded, longer than a builder makes", "beyond the bond rule"])
def test_the_builders_self_check_says_a_stretched_link(link_ang, words):
    """`engines/builders.md` § 2: the builders' self-check refuses a link
    stretched past what a builder makes (1.80 Å), and says too when the bond
    rule does not bond it -- never that the backbone is broken.  THE SILENT
    FAILURE: a link the bond rule bonds called a broken backbone."""
    from molbuilder.builders.backends._common import stretched_backbone_link
    said = stretched_backbone_link(_strand_with_link(link_ang))
    assert said is not None and said.endswith(words), said


@pytest.mark.parametrize("sequence", [
    "ARNDC",       # no P, no O3'
    "AR[SEP]C",    # a phosphopeptide: a P, and no backbone of a nucleic acid
])
def test_polymer_orientation_is_silent_on_a_peptide(sequence):
    """A peptide must not trigger the polymer-orientation check -- it's not
    a nucleic acid: the check counts nucleotides only
    (`engines/builders.md` § 2).  The silent failure (F12's review,
    2026-11-18): any atom named P read as a backbone phosphate, so every
    phosphopeptide of two residues or more was warned "disconnected
    backbone"."""
    pytest.importorskip("PeptideBuilder")
    from molbuilder.peptide import build_peptide
    s = build_peptide(sequence)
    issues = validate(s, SiestaConfig(), calculation="optimization", stated=frozenset())
    assert [i for i in issues if i.where == "polymer.orientation"] == []



# --------------------------------------------------------------------- #
#  Cell: determinant + volume                                           #
# --------------------------------------------------------------------- #


def test_cell_determinant_zero_is_error(water_structure):
    """A degenerate cell (det == 0) is unusable; flag as error and
    skip the volume check below."""
    cell = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float)
    issues = validate(water_structure, SiestaConfig(), cell=cell, calculation="optimization", stated=frozenset())
    # "degenerate" and "left-handed" are two faults with two different
    # repairs, so each has its own id and the checker reports one.
    errs = [i for i in issues if i.where == "cell.no_volume"]
    assert len(errs) == 1, [i.where for i in issues]
    assert errs[0].severity == "error"
    assert not [i for i in issues if i.where == "cell.left_handed"], (
        "a flat cell is not a handedness problem")


def test_a_mirrored_box_is_measured_as_any_other(water_structure):
    """A mirrored cell has a volume and images like any other, so the
    geometry's measurements are asked of it (`validation/geometry.py`; the
    user, 2026-12-04: "they're all advisory").  THE SILENT FAILURE: 2.96.0
    stopped measuring at a negative determinant, so a mirrored 4 Å box's
    images were never said."""
    heard = {}
    for name, cell in (("right", np.diag([4.0, 4.0, 4.0])),
                       ("mirrored", np.diag([4.0, 4.0, -4.0]))):
        heard[name] = [(i.where, i.severity) for i in validate(
            water_structure, SiestaConfig(), cell=cell,
            calculation="optimization", stated=frozenset()) if i.where == "cell.image_distance"]
    assert heard["mirrored"] == heard["right"] == [
        ("cell.image_distance", "warn")], heard


def test_cell_determinant_negative_is_said_never_refused(water_structure):
    """A left-handed cell (negative det) runs in SIESTA -- the volume's
    absolute value (`volcel.f`), the reciprocal vectors by the signed triple
    product (`reclat.f`) -- so it is said, never refused
    (`model/structure-periodicity.md` § 6.1a)."""
    cell = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float) * 10
    issues = validate(water_structure, SiestaConfig(), cell=cell, calculation="optimization", stated=frozenset())
    errs = [i for i in issues if i.where == "cell.left_handed"]
    assert len(errs) == 1, [i.where for i in issues]
    assert errs[0].severity == "warn"
    assert not [i for i in issues if i.where == "cell.no_volume"], (
        "a mirrored cell has volume; it is the wrong way round, not empty")



def test_cell_volume_tight_is_warn(water_structure):
    """Cell volume / atom-bounding-volume < 3 -- molecule fills the box."""
    # Water bounding box ~1 x 1 x 1 Å^3 -> atom_box ~1.  Cell 1 Å -> det = 1.
    cell = np.eye(3) * 1.0
    issues = validate(water_structure, SiestaConfig(), cell=cell, calculation="optimization", stated=frozenset())
    vol = [i for i in issues if i.where == "cell.volume"]
    assert len(vol) == 1
    assert vol[0].severity == "warn"



def test_cell_volume_generous_no_warn(water_structure):
    """A 30 Å cubic box around water is generously vacuum-padded."""
    issues = validate(water_structure, SiestaConfig(), cell=_vacuum_cell(30.0), calculation="optimization", stated=frozenset())
    vol = [i for i in issues if i.where == "cell.volume"]
    assert vol == []



# --------------------------------------------------------------------- #
#  Cell: atom-to-nearest-image distance                                 #
# --------------------------------------------------------------------- #


def test_image_distance_too_close_is_warn(water_structure):
    """A 5 Å cubic cell makes water see its own image ~5 Å away --
    well below the 6 Å "atoms still interacting" threshold."""
    cell = _vacuum_cell(5.0)
    issues = validate(water_structure, SiestaConfig(), cell=cell, calculation="optimization", stated=frozenset())
    msgs = [i for i in issues if i.where == "cell.image_distance"]
    assert len(msgs) == 1
    assert msgs[0].severity == "warn"



def test_image_distance_generous_no_warn(water_structure):
    """A 30 Å cubic cell puts water's image >25 Å away; safely
    isolated, no warning."""
    issues = validate(water_structure, SiestaConfig(), cell=_vacuum_cell(30.0), calculation="optimization", stated=frozenset())
    assert [i for i in issues if i.where == "cell.image_distance"] == []



# --------------------------------------------------------------------- #
#  Geometry: net dipole in vacuum                                       #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("elements", [["F", "H"], ["F1", "H1"]],
                         ids=["plain", "labelled"])
def test_dipole_in_vacuum_polar_molecule_is_warn(elements):
    """An HF-shaped molecule (H + F at ~0.92 Å) has a strong dipole
    (~1.8 D real, 2.2 D heuristic -- the 0.5 e cap).  In a Gamma-only vacuum
    cell the validator should warn about image-image dipole interactions --
    its atoms written with labels too, each read by its element
    (`model/chemistry.md` § 4)."""
    s = Structure(
        elements=elements,
        positions=np.array([[0.0, 0.0, 0.0], [0.92, 0.0, 0.0]]),
    )
    cfg = SiestaConfig(kgrid=(1, 1, 1))
    issues = validate(s, cfg, cell=_vacuum_cell(30.0), calculation="optimization", stated=frozenset())
    msgs = [i for i in issues if i.where == "geometry.dipole"]
    assert len(msgs) == 1
    assert msgs[0].severity == "warn"
    assert "dipole" in msgs[0].message.lower()



def test_dipole_in_vacuum_nonpolar_molecule_no_warn():
    """N2 has zero dipole by symmetry (homonuclear diatomic).  No warn."""
    s = Structure(
        elements=["N", "N"],
        positions=np.array([[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]]),
    )
    cfg = SiestaConfig(kgrid=(1, 1, 1))
    issues = validate(s, cfg, cell=_vacuum_cell(30.0), calculation="optimization", stated=frozenset())
    assert [i for i in issues if i.where == "geometry.dipole"] == []



# --------------------------------------------------------------------- #
#  SIESTA: kgrid sanity                                                 #
# --------------------------------------------------------------------- #


# The k-grid sanity check trusts the AUTHORITATIVE per-axis periodicity
# (``struct.axis_kind``), never a geometry span-ratio guess (which
# mis-flags real crystals whose atoms don't reach the cell edge).  These
# tests carry the axis_kind their scenario implies, as a real structure would.

def _axis_struct(kind, extent, cell_len, n_atoms=8):
    """Atoms strung along z inside a cell, with an explicit per-axis
    ``axis_kind``.  ``extent``/``cell_len`` set the z span vs the z cell so
    a crystal whose atoms DON'T reach the edge can be represented."""
    zs = np.linspace(0.0, extent, n_atoms)
    pos = np.column_stack([np.zeros(n_atoms), np.zeros(n_atoms), zs])
    cell = np.diag([cell_len, cell_len, cell_len])
    return Structure(elements=["C"] * n_atoms, positions=pos,
                     cell=cell, axis_kind=kind), cell


def test_kgrid_on_isolated_axis_is_warn():
    """k > 1 on an ISOLATED (vacuum) axis is wasted -- flagged off the
    authoritative axis_kind, regardless of how far the atoms span."""
    s, cell = _axis_struct(("isolated", "isolated", "isolated"),
                           extent=2.0, cell_len=20.0)
    cfg = SiestaConfig(kgrid=(4, 4, 1))
    msgs = [i for i in validate(s, cfg, cell=cell, calculation="optimization", stated=frozenset())
            if i.where == "config.kgrid"]
    assert any("K-point grid along x" in i.message
               and "does not repeat" in i.message
               for i in msgs)


def test_kgrid_one_on_a_periodic_axis_is_silent():
    """k == 1 states NOTHING (user rule, 2026-08-20;
    `science/validation.md`): correct for an isolated axis and a
    legitimate Gamma-only choice for a periodic one, so it is validated
    not at all -- even beside a sampled sibling."""
    s, cell = _axis_struct(("periodic", "isolated", "isolated"),
                           extent=3.0, cell_len=6.0)
    cfg = SiestaConfig(kgrid=(1, 4, 1))   # k=1 on the periodic x
    msgs = [i for i in validate(s, cfg, cell=cell, calculation="optimization", stated=frozenset())
            if i.where == "config.kgrid"]
    assert not any("along x" in i.message for i in msgs)


def test_kgrid_periodic_crystal_partial_span_no_false_positive():
    """SCIENTIFIC-AUDIT FIX: a real periodic crystal whose atoms span only
    ~50% of the cell (rocksalt, metals, oxides) with a full k-mesh must NOT
    be flagged 'k>1 wasted'.  The old span-ratio heuristic (periodic iff
    atoms span >85%) mis-read such axes as vacuum -- the false positive that
    told users to drop the k-points a crystal actually needs."""
    # A block spanning ~50% of the cell on EVERY axis.
    corners = np.array([[x, y, z] for x in (0.0, 3.0)
                        for y in (0.0, 3.0) for z in (0.0, 3.0)])
    cell = np.diag([6.0, 6.0, 6.0])
    s = Structure(elements=["C"] * 8, positions=corners, cell=cell,
                  axis_kind=("periodic", "periodic", "periodic"))
    cfg = SiestaConfig(kgrid=(4, 4, 4))
    msgs = [i for i in validate(s, cfg, cell=cell, calculation="optimization", stated=frozenset())
            if i.where == "config.kgrid"]
    assert msgs == [], (
        f"periodic crystal (50% span) with a full k-mesh must not warn; "
        f"got {[i.message for i in msgs]}")


def test_kgrid_long_vacuum_padded_axis_no_false_positive():
    """A 12-mer DNA in an 80 Å vacuum cell (isolated z) with k=1 on the
    long molecular axis is correct vacuum, NOT under-sampled -- no warn on
    the isolated long axis."""
    s, cell = _axis_struct(("isolated", "isolated", "isolated"),
                           extent=30.0, cell_len=80.0)
    cfg = SiestaConfig(kgrid=(1, 1, 1))    # Gamma-only, correct for vacuum
    msgs = [i for i in validate(s, cfg, cell=cell, calculation="optimization", stated=frozenset())
            if i.where == "config.kgrid"]
    assert not any("along z" in i.message for i in msgs)



def test_all_gamma_in_vacuum_no_warn(water_structure):
    """Pure 1x1x1 Gamma in vacuum is the molecule case; no kgrid warning."""
    cell = _vacuum_cell(30.0)
    cfg = SiestaConfig(kgrid=(1, 1, 1))
    issues = validate(water_structure, cfg, cell=cell, calculation="optimization", stated=frozenset())
    assert [i for i in issues if i.where == "config.kgrid"] == []



class TestImageDistanceOnlyCrossesVacuum:
    """The image-distance check measures ARTEFACTS, so it may only step along
    isolated (vacuum) axes.

    Along a periodic axis the neighbouring cell holds the crystal's real
    neighbours -- bulk gold sits 2.88 Å across the boundary by construction --
    and along a transport axis the device is meant to tile seamlessly.  Stepping
    there reported the intended physics as a defect: a warn on every crystal and
    every junction (owner's catch, 2026-07-29).  Same reasoning as containment
    being required on non-periodic axes only (structure-periodicity.md § 2).
    """

    @staticmethod
    def _au_bulk():
        """4 Au atoms in a 2.88 Å cube: nearest neighbours ARE across the
        boundary."""
        s = Structure(elements=["Au"] * 4,
                      positions=np.array([[0.00, 0.00, 0.00],
                                          [1.44, 1.44, 0.00],
                                          [1.44, 0.00, 1.44],
                                          [0.00, 1.44, 1.44]]))
        s = s.replace(cell=np.diag([2.88, 2.88, 2.88]))
        return s

    def _wheres(self, s):
        return {i.where for i in validate_geometry(s, s.resolve_cell())}

    def test_a_fully_periodic_crystal_is_not_reported(self):
        """A 3-D crystal has no vacuum direction, so it has no artificial
        images at all and the check is NOT APPLICABLE -- which is different from
        a check that could not run, so it stays quiet rather than reporting
        itself (contrast clause F4's "say so as info" in
        docs/science/validation.md § 4.1)."""
        s = self._au_bulk()
        s = s.replace(axis_kind=("periodic", "periodic", "periodic"))
        assert "cell.image_distance" not in self._wheres(s)

    def test_a_transport_axis_is_not_reported_either(self):
        """The device tiles along the transport direction by design."""
        s = self._au_bulk()
        s = s.replace(axis_kind=("periodic", "periodic", "transport"))
        assert "cell.image_distance" not in self._wheres(s)

    def test_a_slab_is_measured_across_its_vacuum_axis_only(self):
        """periodic in-plane, isolated out-of-plane: the out-of-plane gap is
        exactly what should be checked."""
        s = Structure(elements=["Au", "Au"],
                      positions=np.array([[0.0, 0.0, 0.0], [1.44, 1.44, 0.0]]),
                      vacuum=(0.0, 0.0, 1.0))
        s = s.replace(cell=np.diag([2.88, 2.88, 2.0]),
                      axis_kind=("periodic", "periodic", "isolated"))
        found = [i for i in validate_geometry(s, s.resolve_cell())
                 if i.where == "cell.image_distance"]
        assert found, "the slab's vacuum gap must still be checked"
        # 2.0 Å cell along c with a flat slab -> the images are 2 Å apart.
        assert "2.00" in found[0].message
        # And the message says WHICH direction was measured.
        assert "direction(s) c" in found[0].message

    def test_an_all_isolated_molecule_is_measured_in_every_direction(self):
        """The hemeC shape: every axis is vacuum, so every axis is measured and
        the message names all three."""
        s = Structure(elements=["C", "C"],
                      positions=np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
                      vacuum=(1.0, 1.0, 1.0))
        found = [i for i in validate_geometry(s, s.resolve_cell())
                 if i.where == "cell.image_distance"]
        assert found and "direction(s) a, b, c" in found[0].message

    def test_the_helper_refuses_to_step_where_it_was_not_asked(self):
        """Unit-level: a translation along a non-permitted axis must not be
        considered even when it is the shortest one."""
        from molbuilder.validation.geometry import _min_image_distance
        pos = np.array([[0.0, 0.0, 0.0]])
        cell = np.diag([2.0, 40.0, 40.0])     # x images are 2 Å away
        assert _min_image_distance(pos, cell, axes=[0]) == pytest.approx(2.0)
        # Not allowed to step along x -> the nearest permitted image is 40 Å.
        assert _min_image_distance(pos, cell, axes=[1, 2]) == pytest.approx(40.0)
        # Nothing steppable at all -> no artificial images exist.
        assert _min_image_distance(pos, cell, axes=[]) == float("inf")
