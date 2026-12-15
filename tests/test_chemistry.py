"""Tests for molbuilder.chemistry: phosphate charge + protonation.

We synthesize phosphate diesters of various protonation states (rather
than depending on rdkit / tleap) so the test runs in any environment.
The synthetic geometries use realistic bond lengths -- P-O ~1.5 A,
non-bridging O-O ~2.45 A -- so the proximity-based adjacency works
correctly without spuriously bonding the two non-bridging Os to each
other.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from molbuilder.chemistry import (
    formal_charge_from_phosphates,
    protonate_phosphate_oxygens,
)
from molbuilder.structure import Structure


def _diester(*, op1_h: bool, op2_h: bool) -> Structure:
    """Synthetic R-O-P(O*)(O*)-O-R' with optional Hs on OP1, OP2.

    Geometry is correct sp3 around P (O-P-O ~109 deg).  This avoids the
    pitfall where two non-bridging Os end up close enough to be picked
    up as bonded by the distance-based adjacency code.
    """
    base = [
        ("C", "C5'", -2.5, 0.0, 0.0),
        ("O", "O5'", -1.4, 0.0, 0.0),
        ("P", "P",    0.0, 0.0, 0.0),
        ("O", "OP1",  0.0, 1.5, 0.0),
        ("O", "OP2",  0.0,-0.8, 1.3),
        ("O", "O3'",  1.4, 0.0, 0.0),
        ("C", "C3'",  2.5, 0.0, 0.0),
    ]
    if op1_h:
        base.append(("H", "HOP1", 0.45, 2.36, 0.0))
    if op2_h:
        base.append(("H", "HOP2", 0.30,-1.55, 1.95))
    return Structure(
        elements=[r[0] for r in base],
        positions=np.array([[r[2], r[3], r[4]] for r in base], dtype=float),
        atom_names=[r[1] for r in base],
        residue_ids=[1] * len(base),
        residue_names=["DA"] * len(base),
        chain_ids=["A"] * len(base),
    )


# --------------------------------------------------------------------- #
#  Charge detection                                                     #
# --------------------------------------------------------------------- #


def test_charge_fully_deprotonated():
    s = _diester(op1_h=False, op2_h=False)
    assert formal_charge_from_phosphates(s) == -1


def test_charge_fully_protonated():
    s = _diester(op1_h=True, op2_h=True)
    assert formal_charge_from_phosphates(s) == 0


@pytest.mark.parametrize("op1_h, op2_h", [(True, False), (False, True)])
def test_charge_partially_protonated(op1_h, op2_h):
    """Either OP1-H or OP2-H present (not both) -> formally neutral."""
    s = _diester(op1_h=op1_h, op2_h=op2_h)
    assert formal_charge_from_phosphates(s) == 0


# --------------------------------------------------------------------- #
#  Protonation                                                          #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("op1_h, op2_h", [(True, False), (False, True)])
def test_protonate_idempotent_when_already_neutral(op1_h, op2_h):
    """Already-neutral phosphate must NOT have an extra H tacked on."""
    s = _diester(op1_h=op1_h, op2_h=op2_h)
    n_before = s.n_atoms
    s2, n = protonate_phosphate_oxygens(s)
    assert n == 0
    assert s2.n_atoms == n_before


def test_protonate_adds_one_H_for_charge_minus_one():
    s = _diester(op1_h=False, op2_h=False)
    s2, n = protonate_phosphate_oxygens(s)
    assert n == 1
    assert formal_charge_from_phosphates(s2) == 0
    # Idempotent: a second pass is a no-op
    _, n2 = protonate_phosphate_oxygens(s2)
    assert n2 == 0


def test_protonate_geometry():
    """The new H sits at 0.96 A from its O at 109.47 deg from P-O axis."""
    s = _diester(op1_h=False, op2_h=False)
    s2, _ = protonate_phosphate_oxygens(s)
    p_pos = s2.positions[2]
    # The implicit P=O is OP1 (alphabetically first); H goes on OP2 (idx 4).
    op2_pos = s2.positions[4]
    h_pos   = s2.positions[-1]
    d = float(np.linalg.norm(h_pos - op2_pos))
    assert abs(d - 0.96) < 0.01, f"O-H = {d:.3f} A"
    v_op = p_pos - op2_pos; v_op /= np.linalg.norm(v_op)
    v_oh = h_pos  - op2_pos; v_oh /= np.linalg.norm(v_oh)
    ang = math.degrees(math.acos(float(np.dot(v_op, v_oh))))
    assert abs(ang - 109.47) < 0.5, f"P-O-H angle = {ang:.2f} deg"


def test_terminal_phosphate_dianion():
    """3 non-bridging Os, all bare -> charge -2, protonate adds 2 H."""
    elements = ["C", "O", "P", "O", "O", "O"]
    positions = np.array([
        [-2.5, 0.0, 0.0], [-1.4, 0.0, 0.0], [0.0, 0.0, 0.0],
        [ 0.0, 1.5, 0.0], [ 0.0,-0.8, 1.3], [ 0.0,-0.8,-1.3],
    ])
    s = Structure(elements=elements, positions=positions,
                  atom_names=["C5'", "O5'", "P", "OP1", "OP2", "OP3"])
    assert formal_charge_from_phosphates(s) == -2
    s2, n = protonate_phosphate_oxygens(s)
    assert n == 2
    assert formal_charge_from_phosphates(s2) == 0


def test_no_phosphate_no_op():
    """Peptide-like structure (no P) is unchanged."""
    elements = ["C", "C", "N", "O", "H"]
    positions = np.array([[0,0,0],[1.5,0,0],[2.0,1.0,0],[1.5,-1,0],[0,-1,0]],
                         dtype=float)
    s = Structure(elements=elements, positions=positions,
                  atom_names=["C","C","N","O","H"])
    assert formal_charge_from_phosphates(s) == 0
    _, n = protonate_phosphate_oxygens(s)
    assert n == 0


def test_empty_structure():
    s = Structure(elements=[], positions=np.zeros((0, 3)))
    assert formal_charge_from_phosphates(s) == 0
    _, n = protonate_phosphate_oxygens(s)
    assert n == 0


# --------------------------------------------------------------------- #
#  _drop_overlapping_hydrogens: ghost-H removal                         #
# --------------------------------------------------------------------- #


def test_drop_overlapping_hydrogens_h_on_heavy_drops_only_the_h():
    """The dominant failure mode: an H placed at its parent heavy
    atom's coordinates by RDKit's AddHs(addCoords=True).  The ghost
    H is dropped; the heavy atom stays."""
    from molbuilder.chemistry import _drop_overlapping_hydrogens
    s = Structure(
        elements=["C", "H", "H"],
        positions=np.array([
            [0.0, 0.0, 0.0],     # heavy C
            [0.0, 0.0, 0.0],     # ghost H (zero distance from C)
            [1.10, 0.0, 0.0],    # real C-H bond
        ], dtype=float),
    )
    out = _drop_overlapping_hydrogens(s)
    assert out.elements == ["C", "H"], out.elements
    # The kept H must be the one at 1.10 A, not the ghost.
    assert float(out.positions[1, 0]) == pytest.approx(1.10)


def test_drop_overlapping_hydrogens_h_h_pair_keeps_one():
    """Pre-fix: a symmetric pass marked BOTH H atoms of an H-H ghost
    pair as overlapping (each saw the other within 0.05 A) and dropped
    them both -- silently removing real protons.  The fix tracks
    which atoms are already-marked-dropped so the second H can't
    cause the first to be dropped.  Net effect: one H survives."""
    from molbuilder.chemistry import _drop_overlapping_hydrogens
    s = Structure(
        elements=["O", "H", "H"],
        positions=np.array([
            [0.00, 0.0, 0.0],    # parent O
            [0.96, 0.0, 0.0],    # H1
            [0.96, 0.0, 0.0],    # H2 -- ghost copy of H1 (zero distance)
        ], dtype=float),
    )
    out = _drop_overlapping_hydrogens(s)
    # Pre-fix: 0 H survived.  Post-fix: exactly 1 H survives.
    assert out.elements.count("H") == 1, (
        f"H-H ghost pair: expected 1 H to survive, got {out.elements}"
    )
    # The O is never touched (heavy atoms are not candidates).
    assert "O" in out.elements


def test_drop_overlapping_hydrogens_no_overlap_returns_struct_unchanged():
    """Identity case: no ghosts, no removals -- every atom stays, where it
    was."""
    from molbuilder.chemistry import _drop_overlapping_hydrogens
    s = Structure(
        elements=["O", "H", "H"],
        positions=np.array([
            [0.000, 0.000, 0.000],
            [0.957, 0.000, 0.000],
            [-0.24, 0.927, 0.000],
        ], dtype=float),
    )
    out = _drop_overlapping_hydrogens(s)
    assert list(out.elements) == list(s.elements)
    assert np.array_equal(np.asarray(out.positions), np.asarray(s.positions))


# --------------------------------------------------------------------- #
#  Spin/charge parity + open-shell metal detection                      #
# --------------------------------------------------------------------- #


class TestTotalElectrons:
    def test_water_neutral(self):
        from molbuilder.chemistry import total_electrons
        s = Structure(elements=["O", "H", "H"],
                      positions=np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]]))
        assert total_electrons(s, charge=0) == 10        # 8 + 1 + 1

    def test_charge_subtracts(self):
        from molbuilder.chemistry import total_electrons
        s = Structure(elements=["O", "H", "H"],
                      positions=np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]]))
        assert total_electrons(s, charge=1)  == 9        # OH+ cation
        assert total_electrons(s, charge=-2) == 12       # O²⁻ anion

    def test_unknown_element_raises_keyerror(self):
        from molbuilder.chemistry import total_electrons
        s = Structure(elements=["O", "Xy"],     # Xy not a real element
                      positions=np.array([[0, 0, 0], [1, 0, 0]]))
        with pytest.raises(KeyError, match="unknown element symbol"):
            total_electrons(s, charge=0)


class TestAPdbMetalArrivesDecoded:
    def test_a_pdb_metal_arrives_decoded_so_nothing_downstream_folds(self):
        """SCIENCE, and the boundary rule along one real path.

        PDB columns 77-78 are written uppercase -- `FE`, `MG`, `CL` -- and the
        READER decodes that, because uppercase IS the field's convention.  So
        the chemistry facts never see `FE` and have no reason to
        capitalize-match; folding downstream is what turns `CA` into calcium.

        Contract: `model/chemistry.md` § 3 -- a file is authoritative and is
        decoded at the format; a person's label is gated at create/add/modify;
        nothing anywhere folds case.
        """
        from molbuilder.chemistry import analyze_structure
        line = list(" " * 80)
        def put(col, text): line[col - 1:col - 1 + len(text)] = list(text)
        put(1, "HETATM"); put(7, "    1"); put(13, "FE  "); put(18, "HEM")
        put(22, "A"); put(23, "   1")
        put(31, "   0.000"); put(39, "   0.000"); put(47, "   0.000")
        put(77, "FE")
        s = Structure.from_pdb("".join(line) + "\n")

        assert s.elements   == ["Fe"], "the reader must decode cols 77-78"
        assert s.atom_names == ["FE"], "the atom NAME is carried verbatim"
        assert analyze_structure(s).metals == ["Fe"]


class TestExplainMetalSpin:
    def test_fe_high_spin_quintet(self):
        from molbuilder.chemistry import explain_metal_spin
        msg = explain_metal_spin("Fe", 4)
        assert msg is not None
        assert "Fe(II)" in msg
        assert "high-spin" in msg

    def test_fe_high_spin_ferric(self):
        from molbuilder.chemistry import explain_metal_spin
        msg = explain_metal_spin("Fe", 5)
        assert msg is not None
        assert "Fe(III)" in msg
        assert "5/2" in msg

    def test_unknown_combo_returns_none(self):
        """No entry for (Fe, 99) -- silent None rather than a
        misleading made-up hint."""
        from molbuilder.chemistry import explain_metal_spin
        assert explain_metal_spin("Fe", 99) is None

    def test_a_labelled_iron_still_gets_its_hint(self):
        """`Fe1`/`Fe2` are two iron species, so the spin hint applies to both.
        `FE` does not, and returning None is the honest answer -- the caller
        that owns the label already had it refused at the gate.
        """
        from molbuilder.chemistry import explain_metal_spin
        assert explain_metal_spin("Fe",  4) is not None
        assert explain_metal_spin("Fe1", 4) == explain_metal_spin("Fe", 4)
        assert explain_metal_spin("FE",  4) is None


# --------------------------------------------------------------------- #
#  PySCF ECP (pseudopotential) resolution                              #
#  Shared between Build's pyscf/input.py and pyscf/vibration_emitters.  #
#  Tests below pin the cross-engine rule so the two emitters can't     #
#  drift on ECP handling.                                              #
# --------------------------------------------------------------------- #


class TestResolvePyscfEcp:
    def _fe(self):
        return Structure(elements=["Fe", "N", "N"],
                         positions=np.array([[0, 0, 0], [2, 0, 0], [-2, 0, 0]]))

    def _pt(self):
        return Structure(elements=["Pt", "Cl", "Cl"],
                         positions=np.array([[0, 0, 0], [2, 0, 0], [-2, 0, 0]]))

    def _organic(self):
        return Structure(elements=["C", "H", "H", "H", "H"],
                         positions=np.array([[0, 0, 0], [1, 0, 0],
                                             [-1, 0, 0], [0, 1, 0], [0, -1, 0]]))


    def test_a_name_and_a_selector_produce_a_per_element_map(self):
        """The only output shape: ``{element: ecp}`` for what matched."""
        from molbuilder.pyscf.ecp import resolve_ecp as resolve_pyscf_ecp
        assert resolve_pyscf_ecp(self._pt(), "lanl2dz", ["Pt"]) == {
            "Pt": "lanl2dz"}

    def test_star_means_every_element_present_not_the_heavy_ones(self):
        """``["*"]`` is ALL atoms.  No Z threshold survives -- the point
        of the ruling is that nothing in the code decides what "heavy"
        means, so Cl and H are selected exactly as readily as Pt."""
        from molbuilder.pyscf.ecp import resolve_ecp as resolve_pyscf_ecp
        assert resolve_pyscf_ecp(self._pt(), "lanl2dz", ["*"]) == {
            "Pt": "lanl2dz", "Cl": "lanl2dz"}
        assert resolve_pyscf_ecp(self._organic(), "lanl2dz", ["*"]) == {
            "C": "lanl2dz", "H": "lanl2dz"}

    def test_a_prefix_pattern_selects_by_symbol(self):
        from molbuilder.pyscf.ecp import resolve_ecp as resolve_pyscf_ecp
        assert resolve_pyscf_ecp(self._pt(), "lanl2dz", ["C*"]) == {
            "Cl": "lanl2dz"}          # Cl, and Pt is not a C-something

    def test_several_patterns_union(self):
        from molbuilder.pyscf.ecp import resolve_ecp as resolve_pyscf_ecp
        assert resolve_pyscf_ecp(self._pt(), "lanl2dz", ["Pt", "Cl"]) == {
            "Pt": "lanl2dz", "Cl": "lanl2dz"}

    def test_a_pattern_matches_the_label_or_its_element_but_never_a_fold(self):
        """Case IS the format, and the RESULT is keyed by the label.

        An `ecp={"Au": ...}` never reaches an atom the emitted `atom=` block
        calls `Au1`, so `["Au"]` selects both species of a labelled pair and
        keys the answer by their labels.  `["pt"]` selects nothing: folding it
        is exactly the implicit behaviour this function's own docstring
        rejects.
        """
        from molbuilder.pyscf.ecp import resolve_ecp as resolve_pyscf_ecp
        assert resolve_pyscf_ecp(self._pt(), "lanl2dz", ["pt"]) is None
        assert resolve_pyscf_ecp(self._pt(), "lanl2dz", ["Pt"]) == {
            "Pt": "lanl2dz"}

        two = Structure(elements=["Au1", "Au2"],
                        positions=np.array([[0., 0., 0.], [2.9, 0., 0.]]))
        assert resolve_pyscf_ecp(two, "lanl2dz", ["Au"]) == {
            "Au1": "lanl2dz", "Au2": "lanl2dz"}
        assert resolve_pyscf_ecp(two, "lanl2dz", ["Au1"]) == {
            "Au1": "lanl2dz"}

    def test_empty_means_empty_on_either_side(self):
        """No ECP, and never "pick one for me"."""
        from molbuilder.pyscf.ecp import resolve_ecp as resolve_pyscf_ecp
        assert resolve_pyscf_ecp(self._pt(), "lanl2dz", [])      is None
        assert resolve_pyscf_ecp(self._pt(), "",        ["*"])   is None
        assert resolve_pyscf_ecp(self._pt(), "",        [])      is None
        assert resolve_pyscf_ecp(self._pt(), "   ",     ["*"])   is None
        assert resolve_pyscf_ecp(self._pt(), "lanl2dz", ["", " "]) is None

    def test_a_pattern_matching_nothing_present_adds_nothing(self):
        """Declaring Xe in a structure with no Xe emits no ECP -- the
        deck says what is there.  ``validation`` is where a selector
        that matched nothing gets pointed out."""
        from molbuilder.pyscf.ecp import resolve_ecp as resolve_pyscf_ecp
        assert resolve_pyscf_ecp(self._pt(), "lanl2dz", ["Xe"]) is None

    def test_nothing_is_added_for_a_structure_that_declared_none(self):
        """No Z threshold adds an ECP: the user gets what they asked for,
        which is nothing."""
        from molbuilder.pyscf.ecp import resolve_ecp as resolve_pyscf_ecp
        assert resolve_pyscf_ecp(self._pt(), "", []) is None


# --------------------------------------------------------------------- #
#  A species LABEL is the user's; the element is ours to derive.        #
#                                                                       #
#  `Au1`/`Au2` -- two gold species with different basis or pseudo -- is #
#  ordinary input.  SIESTA's `%block ChemicalSpeciesLabel` is           #
#  `index Z label` for exactly that reason.                            #
#                                                                       #
#  Contract: `chemistry.resolve_element`.                               #
# --------------------------------------------------------------------- #

class TestSpeciesLabel:

    @staticmethod
    def _two_golds() -> Structure:
        return Structure(elements=["Au1", "Au2"],
                         positions=np.array([[0., 0., 0.], [2.9, 0., 0.]]))

    def test_a_trailing_index_is_the_only_thing_read_off_a_label(self):
        """`Au1` is `Au` plus an index.  That is the WHOLE rule -- the name is
        then looked up verbatim, so nothing is folded, stripped or guessed.
        """
        from molbuilder.chemistry import resolve_element
        from molbuilder.structure import split_species_label
        assert split_species_label("Au1") == ("Au", 1)
        assert split_species_label("Au12") == ("Au", 12)
        assert split_species_label("Au") == ("Au", None)
        assert resolve_element("Au1") == "Au"
        assert resolve_element(" Au ") == "Au"

    def test_case_is_never_corrected_because_correcting_it_invents_elements(self):
        """SCIENCE. `CA` folds to calcium and `CO` to cobalt -- both real
        elements, so a fold produces a WRONG STRUCTURE that no later check can
        catch, because nothing records that a guess happened.

        The refusal carries the correction so the user can apply it knowingly.
        Contract: `model/chemistry.md` § 3.
        """
        from molbuilder.chemistry import resolve_element
        for typo, meant in (("au", "Au"), ("FE", "Fe"), ("CA", "Ca")):
            with pytest.raises(KeyError) as exc:
                resolve_element(typo)
            assert typo in str(exc.value) and meant in str(exc.value)

    def test_a_label_naming_no_element_is_refused_not_guessed(self):
        """The refusal is the whole point: there is no sensible Z for 'Xx',
        and the alternative to raising is emitting one anyway.  An element
        denotes Z >= 1, so ASE's dummy atom `X` (Z = 0), which its table
        lists, is refused too -- written into a deck it is a ghost species.
        Contract: `model/chemistry.md` § 3.
        """
        from molbuilder.chemistry import resolve_element
        for junk in ("Xx", "", "  ", "42", "X", "X1"):
            with pytest.raises(KeyError):
                resolve_element(junk)

    def test_the_emitted_block_carries_the_label_and_the_right_Z(self):
        """SCIENCE, and the END PRODUCT: what SIESTA is actually handed.

        `1 79 Au1` -- the user's label in column 3, gold's atomic number in
        column 2.  Before 2026-09-09 this block read `1 0 Au1`: SIESTA
        accepts Z=0 as a ghost species, so the run would start and be
        silently wrong rather than fail.
        """
        from molbuilder.transport.transiesta import _emit_geometry
        # THE JUNCTION'S BOX, which the transport geometry block writes
        # verbatim -- a junction always states one (`engines/transport.md`
        # § 2a.9).
        golds = self._two_golds().replace(
            cell=np.diag([8.0, 8.0, 8.0]),
            axis_kind=("isolated", "isolated", "transport"))
        block = [l.split() for l in _emit_geometry(golds, None)
                 if "Au" in l and l.strip().startswith(("1", "2"))]
        assert block == [["1", "79", "Au1"], ["2", "79", "Au2"]], block

    def test_an_unresolvable_species_stops_the_emitter_rather_than_shipping_Z0(self):
        """The defect, stated as its failure: a species with no element must
        not reach an engine input at all.
        """
        from molbuilder.transport.transiesta import _emit_geometry
        s = Structure(elements=["Xx"], positions=np.zeros((1, 3)),
                      cell=np.diag([8.0, 8.0, 8.0]),
                      axis_kind=("isolated", "isolated", "transport"))
        with pytest.raises(KeyError):
            _emit_geometry(s, None)

    def test_is_atom_is_how_the_question_gets_asked(self):
        """SCIENCE. `el == "P"` says a labelled species is not that element,
        and the obvious repair -- `el.capitalize() == sym` -- makes `CA`
        calcium again.  Both failures are silent, so the question needs one
        door.

        Every element comparison in `molbuilder/` goes through this.

        Contract: `model/chemistry.md` § 3.
        """
        from molbuilder.chemistry import is_atom
        assert is_atom("Au1", "Au") is True     # a label IS its element
        assert is_atom("Au",  "Au") is True
        assert is_atom("au",  "Au") is False    # no fold, ever
        assert is_atom("Xx",  "Au") is False    # unreadable is not a match
        assert is_atom("Ca",  "C")  is False    # calcium is not carbon

    def test_a_labelled_species_is_recognised_as_its_element(self):
        """A label must not hide an atom from the checks that read elements.

        Until 2026-09-09 these folded case instead of resolving, so a
        deliberate `Fe1`/`Fe2` was invisible: the element count answered 0 and
        the open-shell detector found no metal -- and the metals the facts
        report are what the electronic state's detection decides from.

        Iron, not gold, because iron is where open-shell decides something:
        gold is closed-shell in any structure big enough to matter
        (`electronic_state.NOBLE_CLUSTER_THRESHOLD`, and the surface-DFT
        convention it records).
        """
        from molbuilder.chemistry import (analyze_structure, count_element,
                                          detect_transition_metals)
        two_irons = Structure(
            elements=["Fe1", "Fe2", "N"],
            positions=np.array([[0., 0., 0.], [2.5, 0., 0.], [0., 2., 0.]]))
        assert count_element(two_irons, "Fe") == 2
        assert analyze_structure(two_irons).metals == ["Fe"]
        assert detect_transition_metals(two_irons) == ["Fe"]

    def test_a_labelled_heavy_element_still_earns_its_ECP_warning(self):
        """The same conflation, in the check that most needed not to have it.

        The ECP hint asks "is this element past Kr"; a gold atom labelled
        `Au1` must still get the warning that all-electron gold is wrong twice
        over -- cost and missing scalar relativity.
        """
        from molbuilder.validation.pyscf import (
            _check_ecp_declared_for_the_atoms_that_usually_want_one as _ecp)
        issues = _ecp(self._two_golds(), basis="sto-3g", ecp=None,
                      ecp_atoms=None, engine_label="PySCF")
        assert [i.severity for i in issues] == ["warn"], issues
        assert "Au1" in issues[0].message

    def test_validation_blocks_the_bad_label_and_only_notes_the_good_one(self):
        """Emission is gated on `validate`, so the readable message arrives
        before the emitter's KeyError does -- and a deliberate `Au1`/`Au2`
        setup is noted once, not warned about on every run.
        """
        from molbuilder.validation.chemistry import check_species_labels
        bad = Structure(elements=["Au", "Xx"], positions=np.zeros((2, 3)))
        assert [i.severity for i in check_species_labels(bad)] == ["error"]

        noted = check_species_labels(self._two_golds())
        assert [i.severity for i in noted] == ["info"]
        assert "Au1 -> Au" in noted[0].message

        plain = Structure(elements=["Au", "S"], positions=np.zeros((2, 3)))
        assert check_species_labels(plain) == []

    @pytest.mark.parametrize("label", ["Xx1", "Au_1"])
    def test_a_label_naming_no_element_is_not_told_to_fetch_a_file(
            self, tmp_path, label):
        """A label that names no element is refused for that, once: no file
        would make it run, so the pseudopotential check leaves it alone.

        THE SILENT FAILURE: a person with a typo told to download a file for
        an element that does not exist -- the file they would never find."""
        from molbuilder.config.siesta import SiestaConfig
        from molbuilder.validation import validate
        bad = Structure(elements=[label], positions=np.zeros((1, 3)))
        errors = [i.where for i in validate(bad, SiestaConfig(),
                                            calculation="optimization",
                                            dest_dir=tmp_path, stated=frozenset())
                  if i.severity == "error"]
        assert "chemistry.species_label" in errors
        assert "config.psml_lib" not in errors, errors


# --------------------------------------------------------------------- #
#  The bond rule (`model/chemistry.md` § 4)                             #
# --------------------------------------------------------------------- #

#: THE BOND RULE'S MEASURED CASES, as the contract states them (the user,
#: 2026-11-28: "Covalent radii × 1.2"; `model/chemistry.md` § 4): each
#: pair, the distance below which it is bonded (two decimals), and a
#: distance the contract names with whether it is a bond there.
_BONDS = {
    "C–O": ("C", "O", 1.70, (1.41, True)),            # methanol's C-O
    "Au–S": ("Au", "S", 2.89, None),
    "Au–Au": ("Au", "Au", 3.26, (2.88, True)),        # the bulk's; 1.0 loses it
    "H–H on one carbon": ("H", "H", 0.74, (1.78, False)),
    "S–H, a cysteine's": ("S", "H", 1.63, (1.34, True)),
    "S–S, a disulfide's": ("S", "S", 2.52, (2.05, True)),
}


@pytest.mark.parametrize("case", list(_BONDS))
def test_two_atoms_are_bonded_closer_than_their_covalent_radii_times_1_2(case):
    """`model/chemistry.md` § 4: two atoms are bonded when closer than the
    sum of their covalent radii (ASE's table, Cordero et al. 2008) times
    1.2 -- each pair bonded 0.01 Å inside the contract's distance and not
    0.01 Å beyond it, at the distance the contract measures as it says.
    THE SILENT FAILURE: a vibration's bond check run over the wrong bonds --
    methanol's C-O missed, or a junction's Au-Au contact lost."""
    from molbuilder.chemistry import bonds_of
    a, b, below, measured = _BONDS[case]

    def bonded(d):
        return [bond[:2] for bond in bonds_of(
            (a, b), np.array([[0.0, 0.0, 0.0], [d, 0.0, 0.0]]))] == [(0, 1)]
    assert bonded(below - 0.01) and not bonded(below + 0.01)
    if measured is not None:
        assert bonded(measured[0]) is measured[1]


def test_a_bond_rule_asked_of_a_label_naming_no_element_is_refused_by_name():
    """`model/chemistry.md` § 4: a label that names no element has no
    covalent radius, and the bond rule refuses it by name rather than
    guess.  THE SILENT FAILURE: an unknown atom bonded to nothing,
    unsaid."""
    from molbuilder.chemistry import bonds_of
    with pytest.raises(ValueError, match="Qq"):
        bonds_of(("Qq", "H"), np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))


def test_a_large_cells_bonds_are_found_in_tens_of_megabytes():
    """`model/structure-periodicity.md` § 2: the one image rule takes a
    block of separations at a time, so a vibration's bonds -- found each
    time its result is opened -- cost a 600-atom cell tens of MB, never the
    hundreds the whole neighbour shell at once would hold.  On a 10 x 10 x
    6 grid of carbons 1.5 Å apart, periodic in the plane and a transport
    axis across it, each carbon bonded to its six neighbours (1.5 Å within
    C-C's 1.82, the diagonal's 2.12 beyond), across every boundary: 1800
    bonds.  THE SILENT FAILURE: a junction's result opened on the page
    holding 670 MB for its bonds, each load."""
    import tracemalloc
    from molbuilder.chemistry import bonds_of
    step, shape = 1.5, (10, 10, 6)
    grid = np.array([(i, j, k) for i in range(shape[0])
                     for j in range(shape[1])
                     for k in range(shape[2])], dtype=float) * step
    cell = np.diag(np.array(shape, dtype=float) * step)
    tracemalloc.start()
    try:
        bonds = bonds_of(("C",) * len(grid), grid, cell=cell,
                         axis_kinds=("periodic", "periodic", "transport"))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(bonds) == len(grid) * 6 // 2
    assert peak < 100e6, f"{peak / 1e6:.0f} MB"


#: THE CHARGE RULES READ BONDS BY THE ONE RULE (`model/chemistry.md` § 1,
#: § 4; the user, 2026-12-04: "One rule: radii × 1.2"): each row a
#: structure -- its elements and Å positions -- and what the rule makes
#: true of its partial charges ``q`` or its dipole ``d`` (Debye).
_WATER = [[0.0, 0.0, 0.0], [0.7572, 0.5865, 0.0], [-0.7572, 0.5865, 0.0]]
_BENZENE_C = [[1.39 * np.cos(np.pi * k / 3), 1.39 * np.sin(np.pi * k / 3),
               0.0] for k in range(6)]
_BENZENE_H = [[2.47 * np.cos(np.pi * k / 3), 2.47 * np.sin(np.pi * k / 3),
               0.0] for k in range(6)]
def _PAULING(delta_en):
    """Pauling's ionic fraction of a bond whose electronegativities differ by
    ``delta_en`` (`model/chemistry.md` § 4, the partial charges)."""
    return 1.0 - np.exp(-0.25 * delta_en ** 2)


def _dipole_of(elements, positions):
    """The dipole estimate of plain elements at ``positions`` -- what a
    labelled copy of the same molecule is held to."""
    from molbuilder.chemistry import estimate_dipole_moment_debye
    return estimate_dipole_moment_debye(
        Structure(elements=elements, positions=np.array(positions)))


_CHARGE_RULE_CASES = {
    "a water written with labels has the water's dipole": (
        ["O1", "H1", "H2"], _WATER,
        lambda q, d: d == pytest.approx(_dipole_of(["O", "H", "H"], _WATER),
                                        abs=1e-9) and d > 1.0),
    "a thiol's S-H, 1.34 Å, is a bond: its hydrogen more positive than the "
    "methyl's": (
        ["C", "S", "H", "H", "H", "H"],
        [[0.0, 0.0, 0.0], [1.82, 0.0, 0.0], [-0.36, 1.03, 0.0],
         [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89], [2.27, 1.27, 0.0]],
        lambda q, d: q[5] > max(q[2:5])),
    "a sodium over a benzene ring moves one C-Na bond's worth": (
        ["C"] * 6 + ["H"] * 6 + ["Na"], _BENZENE_C + _BENZENE_H
        + [[0.0, 0.0, 2.4]],
        lambda q, d: q[12] == pytest.approx(_PAULING(2.55 - 0.93), abs=1e-9)),
    "a lithium fluoride keeps its bond's 0.5 e": (
        ["Li", "F"], [[0.0, 0.0, 0.0], [1.56, 0.0, 0.0]],
        lambda q, d: q[0] == pytest.approx(0.5, abs=1e-12)),
}


@pytest.mark.parametrize("case", list(_CHARGE_RULE_CASES))
def test_the_charge_rules_read_bonds_by_the_one_rule(case):
    """`model/chemistry.md` § 1, § 4 (the user, 2026-12-04: the charge rules
    ask the bond rule, covalent radii x 1.2): a water written with labels --
    ``O1``, ``H1``, ``H2`` -- has the water's dipole, each atom's
    electronegativity read by its element; a thiol's S-H, 1.34 Å, is a bond,
    so its hydrogen is more positive than the methyl's (sulphur pulls harder
    than carbon); a metal's bonds share one bond's worth (the user,
    2026-12-04: "Share one bond's worth") -- a sodium over a benzene ring,
    bonded to every carbon by the rule, carries one C-Na bond's Pauling
    fraction (electronegativities 2.55 and 0.93), a lithium fluoride its
    one bond's capped 0.5 e.  THE SILENT FAILURES: a labelled polar
    molecule reading 0 D, the dipole warning silent; a cysteine's S-H left
    out of every charge rule, beyond a fixed 1.30 Å; a sodium given three
    electrons and a 33 D dipole; an ionic molecule's bond moving nothing,
    its warning silent."""
    from molbuilder.chemistry import (estimate_dipole_moment_debye,
                                      estimate_partial_charges)
    elements, positions, holds = _CHARGE_RULE_CASES[case]
    s = Structure(elements=elements, positions=np.array(positions))
    assert holds(estimate_partial_charges(s), estimate_dipole_moment_debye(s))


def test_a_coordinate_no_number_bonds_nothing():
    """`model/chemistry.md` § 4: an atom at no finite place -- a NaN a file
    holds -- bonds nothing, and the rule answers for the rest, as comparing
    every pair would.  THE SILENT FAILURE: a structure's every check
    stopped by the neighbour search's own error."""
    from molbuilder.chemistry import bonds_of
    positions = np.array([[0.0, 0.0, 0.0], [1.41, 0.0, 0.0],
                          [np.nan, 0.0, 0.0]])
    assert [b[:2] for b in bonds_of(("C", "O", "H"), positions)] == [(0, 1)]


def test_a_large_molecules_bonds_are_found_in_a_few_megabytes():
    """`model/chemistry.md` § 4: where no axis repeats, the bonds are found
    by a neighbour search, so a large structure every calculation is
    checked from -- a protein, a strand of DNA -- pays for its bonds alone.
    A 400-residue polyalanine the peptide builder makes, 4002 atoms, a
    chain with no ring: 4001 bonds, in order, in a few MB.  THE SILENT FAILURE: every
    pair of its atoms held at once, a gigabyte, for a rule every charge
    check asks."""
    pytest.importorskip("PeptideBuilder")
    import tracemalloc
    from molbuilder.builders import build
    from molbuilder.chemistry import bonds_of
    s = build("peptide", "A" * 400).structure
    tracemalloc.start()
    try:
        bonds = bonds_of(s.elements, s.positions)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(bonds) == s.n_atoms - 1
    assert [b[:2] for b in bonds] == sorted(b[:2] for b in bonds)
    assert peak < 50e6, f"{peak / 1e6:.0f} MB"


@pytest.mark.parametrize("z, symbol", [(1, "H"), (79, "Au"), (103, "Lr"),
                                       (104, "Rf"), (118, "Og")])
def test_an_atomic_number_is_named_by_the_one_periodic_table(z, symbol):
    """`model/chemistry.md` § 3 (`r2-8` C-3): an atomic number a SIESTA file
    stores is named by ASE's table, the one :func:`atomic_number` reads, so
    an element labelled by symbol reads back from a run's own file.  THE
    SILENT FAILURE: a hand table stopping at Lr, a structure labelled Rf
    passing every check and its run's .XV refused."""
    from molbuilder.chemistry import atomic_number, symbol_for_z
    assert symbol_for_z(z) == symbol
    assert atomic_number(symbol) == z


@pytest.mark.parametrize("z", [0, 119])
def test_an_atomic_number_outside_the_table_is_refused(z):
    """`model/chemistry.md` § 3: no placeholder for a number no element
    holds -- an unnamed atom would be drawn and written as real.  A guard:
    2.96.0 refused these too."""
    from molbuilder.chemistry import symbol_for_z
    with pytest.raises(ValueError, match="atomic number"):
        symbol_for_z(z)

