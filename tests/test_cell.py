"""The one process line for the cell — resolve once, check once.

Contract: docs/model/structure-periodicity.md § 6.0 (where the atoms sit),
§ 6.1a (both matrices).

The tests below assert on ``where``, never on wording -- a match on message
prose fails on a reworded sentence and PASSES on a deleted check -- and the
central property they pin is ONE FINDING PER CAUSE: a broken box must not arrive wearing
three different names.
"""
from __future__ import annotations

import numpy as np
import pytest

from molbuilder import cell as cellmod
from molbuilder.structure import FROZEN_LABEL, Structure


WATER = np.array([[0.0, 0.0, 0.0],          # flat: zero extent along z
                  [0.757, 0.586, 0.0],
                  [-0.757, 0.586, 0.0]])
ISOLATED = ("isolated", "isolated", "isolated")


def _mol(**kw):
    return Structure(elements=["O", "H", "H"], positions=WATER, **kw)


def _wheres(struct):
    _rc, issues = cellmod.resolve_and_check(struct)
    return [i.where for i in issues]


def _by_id(struct, where):
    _rc, issues = cellmod.resolve_and_check(struct)
    hits = [i for i in issues if i.where == where]
    return hits[0] if hits else None


# --------------------------------------------------------------------- #
#  Matrix A -- what sets the box                                        #
# --------------------------------------------------------------------- #

class TestWhatSetsTheBox:
    """§ 6.1a matrix A, one test per row."""

    def test_an_explicit_cell_is_the_box_and_vacuum_is_ignored(self):
        rc = cellmod.resolve(_mol(cell=np.eye(3) * 20,
                                  vacuum=(5.0, 5.0, 5.0),
                                  axis_kind=ISOLATED))
        assert rc.regime == "manual"
        assert np.allclose(np.diag(rc.box), [20.0, 20.0, 20.0]), (
            "the typed cell must be used verbatim -- not 2 + 2×5")

    def test_a_set_vacuum_makes_the_derived_box(self):
        rc = cellmod.resolve(_mol(vacuum=(2.0, 2.0, 2.0)))
        assert rc.regime == "derived"
        # extent 1.514 × 0.586 × 0  +  2 × 2 on each axis
        assert np.allclose(np.diag(rc.box), [5.514, 4.586, 4.0], atol=1e-6)

    def test_an_unset_vacuum_uses_the_default_gap(self):
        rc = cellmod.resolve(_mol())
        assert rc.stated_vacuum is None, "nobody chose one"
        assert rc.vacuum == (3.0, 3.0, 3.0)
        assert rc.defaulted_axes == (0, 1, 2)

    def test_the_default_gap_does_not_depend_on_the_molecule_s_size(self):
        """3 Å is a vacuum DISTANCE, not a minimum box length (user, 2026-08-03).

        A rule asking "is the box under 3 Å?" would give a large molecule --
        whose box already exceeds 3 Å -- NO gap at all.
        """
        big = Structure(elements=["H", "H"],
                        positions=np.array([[0.0, 0, 0], [20.0, 20.0, 20.0]]))
        assert cellmod.resolve(big).vacuum == (3.0, 3.0, 3.0)
        assert np.allclose(np.diag(cellmod.resolve(big).box), [26.0] * 3)

    def test_vacuum_never_applies_to_a_transport_axis(self):
        rc = cellmod.resolve(_mol(axis_kind=("isolated", "isolated", "transport")))
        assert rc.vacuum[2] == 0.0, "the device length sets a transport axis"
        assert 2 not in rc.defaulted_axes

    def test_a_periodic_axis_with_no_lattice_cannot_resolve(self):
        """A bounding box is not a lattice and never becomes one (§ 3).

        It comes back as ``unresolvable`` rather than an exception: the state is
        a legitimate thing to have loaded and be about to fix, and one code path
        has to serve both "refuse to generate" and "open it so it can be
        corrected" (§ 8.2).
        """
        rc = cellmod.resolve(_mol(axis_kind=("periodic", "isolated", "isolated")))
        assert rc.box is None
        assert rc.unresolvable


# --------------------------------------------------------------------- #
#  Matrix B -- what is checked                                          #
# --------------------------------------------------------------------- #

class TestWhatIsChecked:

    def test_a_healthy_box_is_silent(self):
        assert _wheres(_mol(vacuum=(8.0, 8.0, 8.0))) == []

    def test_a_crystal_is_silent(self):
        """An imported cell whose atoms sit inside it, on periodic axes: the
        commonest state a crystal file has, and nothing to say about it."""
        assert _wheres(_mol(cell=np.eye(3) * 5.6)) == []

    def test_the_default_gap_is_disclosed(self):
        found = _by_id(_mol(), "cell.vacuum_defaulted")
        assert found is not None and found.severity == "info"
        assert "3 Å" in found.message
        # In the currency that matters: vacuum is per side, so the gap between
        # a molecule and its image is TWICE it.
        assert "6 Å" in found.message

    def test_an_ignored_vacuum_is_disclosed(self):
        """§ 3c: the sentence saying why a number you typed stopped mattering
        is said even when the box ALSO has a problem, which is when you most
        need it."""
        found = _by_id(_mol(cell=np.eye(3) * 30, vacuum=(5.0,) * 3,
                            axis_kind=ISOLATED),
                       "cell.vacuum_ignored")
        assert found is not None and found.severity == "info"

    def test_a_vacuum_under_a_typed_cell_moves_nothing_the_engine_gets(self):
        """Under a typed cell the vacuum sets nothing -- the cell is the box
        and the engine offset places the atoms -- so `cell.vacuum_ignored`
        says so, and changing the vacuum moves nothing the engine is handed.

        THE CLAIM IS ASSERTED, NOT THE WORDING.  CONTRACT:
        `model/structure-periodicity.md` § 6.0; § 6.1a (`cell.vacuum_ignored`).
        """
        import numpy as _np
        from molbuilder.cell import to_engine

        def _say_and_placed(vac):
            s = Structure(elements=["H", "H"],
                          positions=_np.array([[0., 0, -3.], [0, 0, 3.]]),
                          cell=_np.diag([20., 20., 20.]), axis_kind=ISOLATED,
                          vacuum=vac)
            return _by_id(s, "cell.vacuum_ignored"), to_engine(s).positions

        said, placed_a = _say_and_placed((2.0, 2.0, 2.0))
        _, placed_b = _say_and_placed((8.0, 8.0, 8.0))
        assert said is not None, "the box-size half is still true"
        _np.testing.assert_allclose(placed_a, placed_b, atol=1e-12)

    def test_no_vacuum_set_under_a_typed_cell_says_nothing_about_vacuum(self):
        """Nothing was chosen, so there is no expectation to correct."""
        got = _wheres(_mol(cell=np.eye(3) * 30, axis_kind=ISOLATED))
        assert "cell.vacuum_ignored" not in got
        assert "cell.vacuum_defaulted" not in got, (
            "a defaulted gap is meaningless under a typed cell -- the box is "
            "the cell, and announcing a 3 Å default would describe a number "
            "that never reaches the calculation")

    def test_a_box_with_no_volume_is_an_error(self):
        found = _by_id(_mol(vacuum=(5.0, 5.0, 0.0)), "cell.no_volume")
        assert found is not None and found.severity == "error"

    def test_a_cell_shorter_than_the_structure_is_said_never_refused(self):
        """SIESTA computes it, the molecule meeting its own image; nothing
        stops the person's box (`model/structure-periodicity.md` § 6.0,
        check 1; the user, 2026-12-04: "they're all advisory").  The
        silent failure: a box the engine runs, refused by molbuilder."""
        found = _by_id(_mol(cell=np.eye(3) * 1.0, axis_kind=ISOLATED),
                       "cell.unfittable")
        assert found is not None and found.severity == "warn"

    def test_a_left_handed_cell_is_said_never_refused(self):
        """SIESTA takes the volume's absolute value (`volcel.f`) and runs a
        mirrored cell (§ 6.1a table B)."""
        found = _by_id(_mol(cell=np.diag([20.0, 20.0, -20.0]),
                            axis_kind=ISOLATED),
                       "cell.left_handed")
        assert found is not None and found.severity == "warn"

    def test_atoms_outside_an_assigned_origin_is_a_warning(self):
        """An origin the person assigned that leaves the atoms outside is
        WARNED -- the edit stands -- and the clearances say which side sticks
        out.  Under the rule it cannot happen: the rule centres atoms that fit.

        Contract: `model/structure-periodicity.md` § 6.0, check 1."""
        s = _mol(cell=np.eye(3) * 20, axis_kind=ISOLATED,
                 engine_offset=np.array([-50.0, -50.0, -50.0]))   # corner at 50 Å
        found = _by_id(s, "cell.atoms_outside")
        assert found is not None and found.severity == "warn"
        # Whose origin it can be, and that every calculation keeps it
        # (§ 6.0, *A stated offset*, *Every stated origin is kept*).
        assert "every calculation keeps it" in found.message, found.message
        assert _by_id(s, "cell.origin_past_periodic_face") is None, (
            "an atom outside along an isolated axis said to be past a "
            "periodic face")
        assert "TranSIESTA" not in found.message, (
            "an isolated molecule told of TranSIESTA's stop on a transport "
            "axis it does not have")
        rc = cellmod.resolve(s)
        assert rc.clearances[0][0] < 0, rc.clearances
        assert _by_id(_mol(cell=np.eye(3) * 20, axis_kind=ISOLATED),
                      "cell.atoms_outside") is None, (
            "the rule left atoms that fit outside the box")

    def test_atoms_outside_are_said_beside_an_axis_too_short(self):
        """§ 6.0, check 1: with an assigned origin the question is where the
        atoms are, so atoms the origin leaves outside along one axis are
        named even where another axis is too short for any placement -- each
        axis said once, by the one note that covers it.  THE SILENT FAILURE:
        the too-short note alone, the atoms outside along a never named."""
        s = _mol(cell=np.diag([20.0, 0.3, 20.0]), axis_kind=ISOLATED,
                 engine_offset=np.array([-50.0, 0.0, -10.0]))
        assert "along b" in _by_id(s, "cell.unfittable").message
        found = _by_id(s, "cell.atoms_outside")
        assert found is not None and "a (isolated)" in found.message \
            and "b (" not in found.message, found

    def test_an_empty_structure_has_nothing_to_say(self):
        assert _wheres(Structure(elements=[], positions=np.zeros((0, 3)))) == []


# --------------------------------------------------------------------- #
#  THE property the whole module exists for                             #
# --------------------------------------------------------------------- #

class TestOneFindingPerCause:
    """A broken box must not arrive wearing three names.

    Each duplicate sends the user to fix something that is not the problem.
    """

    def test_a_zero_volume_box_is_not_also_left_handed(self):
        """det == 0 fails ``det > 0``, so a FLAT cell could be reported as a
        HANDEDNESS problem -- and "swap two lattice vectors" is useless advice
        for a molecule with no thickness."""
        got = _wheres(_mol(vacuum=(5.0, 5.0, 0.0)))
        assert got == ["cell.no_volume"], got

    def test_a_zero_volume_box_is_not_also_uncontained(self):
        """Nothing fits in nothing, so containment fails by construction. The
        volume is the cause; containment is its shadow."""
        assert "cell.atoms_outside" not in _wheres(_mol(vacuum=(5.0, 5.0, 0.0)))

    def test_an_unfittable_cell_is_not_also_uncontained(self):
        """``unfittable`` is the sharper of the two and rules out the repair
        ``atoms_outside`` would suggest: no corner can help."""
        got = _wheres(_mol(cell=np.eye(3) * 1.0, axis_kind=ISOLATED))
        assert "cell.atoms_outside" not in got
        assert "cell.unfittable" in got

    def test_a_left_handed_cell_is_measured_as_any_other(self):
        """A mirrored box has a volume and a projection like any other, so
        what else is true of it is said too -- here a cell shorter than the
        molecule along ``a`` (§ 6.1a table B).  The silent failure: a second
        fact about a mirrored box never said."""
        got = _wheres(_mol(cell=np.diag([0.5, 20.0, -20.0]), axis_kind=ISOLATED))
        assert got == ["cell.left_handed", "cell.unfittable"], got

    def test_an_unresolvable_box_reports_nothing_else(self):
        got = _wheres(_mol(axis_kind=("periodic", "isolated", "isolated")))
        assert got == ["cell.unresolvable"], got


class TestOneThreshold:
    """Every site that asks "does this box have a volume?" asks it the same way."""


    def test_the_resolver_and_the_checker_agree_on_the_boundary(self):
        """``has_volume`` is the ONE answer; nothing recomputes a determinant."""
        rc = cellmod.resolve(_mol(vacuum=(5.0, 5.0, 0.0)))
        assert rc.has_volume is False
        assert rc.volume < cellmod.ZERO_VOLUME_TOL


class TestTwoVerdictsOneChecker:
    """§ 8.2: what the request is FOR decides what a bad box costs."""

    def test_generating_refuses(self):
        """``report()`` raises on error severity, which is the refusal every
        emit door already promises."""
        from molbuilder.issues import ValidationError
        from molbuilder.validation import report
        _rc, issues = cellmod.resolve_and_check(_mol(vacuum=(5.0, 5.0, 0.0)))
        with pytest.raises(ValidationError):
            report(issues)

    def test_loading_reports_the_same_finding_as_a_warning(self):
        """The severity is not softened -- the same Issue is answered to a
        different question, so a broken box still OPENS and can be fixed."""
        from molbuilder.periodicity_gate import notices_for_report
        _rc, issues = cellmod.resolve_and_check(_mol(vacuum=(5.0, 5.0, 0.0)))
        notices = notices_for_report(issues)
        assert [n["where"] for n in notices] == ["cell.no_volume"]
        assert notices[0]["severity"] == "warn", (
            "a loading or modifying door reports; only a generating one refuses")

    def test_a_pair_whose_sidecar_holds_an_unusable_box_still_opens(self,
                                                                    tmp_path):
        """The half § 8.2 describes and the model would not allow.

        `__post_init__` refused a singular cell outright, so a
        `.molstruct.json` holding one made its pair unopenable — and the
        Cell page is the one place a box can be corrected, so the only ways
        out were to hand-edit the sidecar outside molbuilder or delete it and
        lose the labels with it.  A LEFT-HANDED box had always loaded; this
        one is the same kind of wrong and now behaves the same way.
        """
        import numpy as np
        from molbuilder.structure import Structure
        from molbuilder.workingcopy_structure import StructureCodec

        xyz = tmp_path / "t.xyz"
        # THE BOX AS SAVED, through the writer -- the pin made over it, so
        # what is read is a pair as written (`structure-molstruct.md` § 3).
        StructureCodec().write(
            Structure(elements=["Au", "Au"],
                      positions=np.array([[0., 0, 0], [1.4, 1.4, 0]]),
                      cell=np.array([[10., 0, 0], [0, 10., 0], [0, 0, 0.]])),
            xyz)

        out = StructureCodec().load(xyz)          # must not raise
        assert out.cell is not None, "the box the user has to fix was dropped"

        _rc, issues = cellmod.resolve_and_check(out)
        assert [i.where for i in issues] == ["cell.no_volume"], (
            "the box opened without the finding that explains it")

    def test_a_notices_subject_is_its_id_and_cannot_disagree_with_it(self):
        """SCIENCE of a sort: the browser FILTERS on `about`
        (`molview/ui.js`, `n.about === subject`), so a notice whose subject
        disagrees with its id is one the user never sees.

        `about` is derived from `where` (one writer, `periodicity_gate._wire`),
        and this asserts the DERIVATION, for every subject -- not only `cell`.
        """
        from molbuilder.issues import Issue
        from molbuilder.periodicity_gate import notices_for_report
        _rc, issues = cellmod.resolve_and_check(_mol())
        wired = notices_for_report(issues)
        assert wired, "the fixture must produce a notice for this to mean anything"
        for n in wired:
            assert n["about"] == n["where"].split(".")[0]

        # And for the subjects that are NOT cell, through the same door.
        for where, subject in (("append.merge", "append"),
                               ("slab.seam_ok", "slab"),
                               ("cell.no_volume", "cell")):
            said, = notices_for_report([Issue("info", "m", where)])
            assert said["about"] == subject, said


class TestNothingIsWrittenBack:
    """§ 6.1 clause 1: resolved values are VIEWS and never become truth."""

    @pytest.mark.parametrize("kw", [
        {},                                                   # unset vacuum
        {"vacuum": (5.0, 5.0, 0.0)},                          # a broken box
        {"cell": np.eye(3) * 30, "axis_kind": ISOLATED},      # manual regime
        {"cell": np.eye(3) * 30, "axis_kind": ISOLATED,       # ...an origin
         "engine_offset": np.array([1.0, 2.0, 3.0])},         #    assigned
    ])
    def test_resolving_and_checking_leaves_the_structure_alone(self, kw):
        """And the wire view with it: `to_wire` resolves the same box and the
        corner it is drawn at, and writes neither back (§ 6.0: absent means
        the rule answers; a stated offset is never rewritten)."""
        s = _mol(**kw)
        before = (s.cell.copy() if s.cell is not None else None,
                  s.engine_offset.copy() if s.engine_offset is not None else None,
                  s.vacuum, s.axis_kind, s.positions.copy())
        cellmod.resolve_and_check(s)
        s.to_wire()
        assert (s.cell is None) == (before[0] is None)
        if s.cell is not None:
            assert np.array_equal(s.cell, before[0])
        if before[1] is None:
            assert s.engine_offset is None, (
                "the rule's offset was written back as a stated one")
        else:
            assert np.array_equal(s.engine_offset, before[1])
        assert s.vacuum == before[2]
        assert s.axis_kind == before[3]
        assert np.array_equal(s.positions, before[4]), "coordinates moved"


# ===================================================================== #
#  A layered slab's own periodic repeat                                 #
#                                                                       #
#  Contract: docs/science/junction-cell.md.  The junction builder and   #
#  the electrode wizard need the same number, and two copies of "how    #
#  long is the box" is exactly the disagreement the rest of this module #
#  exists to prevent.                                                   #
# ===================================================================== #

def test_detect_layers_groups_by_z():
    z = np.array([0.0, 0.02, 2.35, 2.36, 4.70])   # 3 layers, jitter within
    assert cellmod.detect_layers(z) == pytest.approx([0.01, 2.355, 4.70], abs=1e-3)


def test_bulk_z_period_adds_one_spacing():
    # 4 layers at 2.35 spacing -> span 7.05, +d => period 9.40
    zper, d, n = cellmod.bulk_z_period([0.0, 2.35, 4.70, 7.05])
    assert d == pytest.approx(2.35)
    assert n == 4
    assert zper == pytest.approx(9.40)


def test_bulk_z_period_single_layer_raises():
    with pytest.raises(ValueError):
        cellmod.bulk_z_period([0.0])


def test_layers_that_are_not_evenly_spaced_are_said_and_the_first_spacing_kept():
    """A lead is frozen bulk, so its spacings are the one the slab was
    built with — and a block where they are not is said, never averaged,
    and built on its first spacing; never a stop (the user, 2026-11-18).

    (user ruling, 2026-09-20: "that single value should be the space we
    use... only checking of a single value").  An outlier inside an
    electrode region means the region was mislabelled or was never frozen, and smoothing it over
    hands back a plausible period for a lead that is not bulk.
    """
    layers = [0.0, 2.35, 4.70, 7.05, 10.05]
    msg = cellmod.uneven_layers(layers)
    assert msg is not None
    assert "2.3500" in msg and "3.0000" in msg, (
        f"the spacings must be named so a person can see which one is "
        f"odd: {msg}")
    assert "frozen" in msg, "and the reason it must not vary"
    _zper, d, _n = cellmod.bulk_z_period(layers)
    assert d == pytest.approx(2.35)


def test_a_three_layer_block_the_median_could_not_judge_is_said():
    """With only two spacings a `median` is the mean of both, so the
    outlier would move the answer instead of being caught by it:
    [0, 2.35, 5.35] would give d = 2.675 and a seam 0.33 A too wide,
    silently.  A spread check has no such floor."""
    assert cellmod.uneven_layers([0.0, 2.35, 5.35]) is not None


def test_bulk_z_period_tolerates_the_noise_a_real_junction_carries():
    """The other half: the tolerance must not call real data uneven.  These
    are the L-electrode layer centroids of
    `projects/Au-BDT-Au/.../AuBDTAu_partOpt_frame38`, whose two spacings
    differ by 1e-6 A — the precision the coordinates were written at."""
    assert cellmod.uneven_layers([0.0, 2.400623, 4.801245]) is None
    zper, d, n = cellmod.bulk_z_period([0.0, 2.400623, 4.801245])
    assert n == 3
    assert d == pytest.approx(2.400623)
    assert zper == pytest.approx(4.801245 + 2.400623)


def test_bulk_z_period_admits_what_the_REAL_path_does_to_a_built_lead():
    """The tolerance's whole job, and its only one.

    `modify.add_slab` gives layer z-values that are copies of one number
    (measured spread 8.9e-16 A).  The lead then reaches `bulk_z_period`
    through exactly one door -- a `.xyz` + `.molstruct.json` pair, which
    the codec writes at `12.6f` -- and 1e-6 is the widest spread any of
    the eighteen real labelled junctions shows.  These are those numbers.

    A `.pdb` is not a citable pair, so the codec's six decimals are the
    coarsest precision a lead can arrive at.
    """
    d = 2.3545498678090       # Au(111) at a = 4.0782, straight from add_slab
    exact = [i * d for i in range(6)]
    assert cellmod.uneven_layers(exact) is None        # as built

    six_dp = [round(z, 6) for z in exact]              # through the codec
    gaps = np.diff(six_dp)
    assert gaps.max() - gaps.min() <= 1e-6 + 1e-12, (
        "the codec's own quantization is the only noise on this path")
    assert cellmod.uneven_layers(six_dp) is None
    zper, spacing, n = cellmod.bulk_z_period(six_dp)
    assert n == 6
    assert spacing == pytest.approx(d, abs=1e-6)


def test_the_sentence_never_prints_a_spread_that_looks_equal_to_the_limit():
    """`{spread:.4f}` against `{tol:g}` printed "a spread of 0.0010 A,
    more than 0.001 A" — the same number twice, reading as a
    contradiction to the person told to act on it."""
    msg = cellmod.uneven_layers([0.0, 2.35, 4.70, 7.05, 10.05])
    import re
    nums = re.findall(r"a spread of ([\d.]+) A, more than ([\d.]+) A", msg)
    assert nums, f"the two numbers must both appear: {msg}"
    spread, tol = (float(x) for x in nums[0])
    assert spread > tol, f"printed {spread} > {tol} must be visibly true"


def test_stacking_period_is_abc_on_111_and_abab_otherwise():
    """junction-cell.md § 3.1: (111) repeats every 3 layers, (100)/(110)
    every 2.  The Junction panel's note is driven by this table (served via
    /api/modify/meta), so a wrong number here misinforms the user about
    whether their layer count makes a natural boundary.  § 5: its surfaces,
    in its order -- (100), (110), (111) -- are the ones the Slab panel
    lists."""
    from molbuilder.web.app import create_app
    assert cellmod.STACKING_PERIOD == {"111": 3, "100": 2, "110": 2}
    meta = create_app(config={}).test_client().get(
        "/api/modify/meta").get_json()
    assert meta["fcc_planes"] == ["100", "110", "111"], meta["fcc_planes"]


class TestInterplanarSpacingIsDerivedNotTabulated:
    """PINS: `science/junction-cell.md` § 2 — the layer spacing of a surface.

    ONE RULE, NOT THREE LITERALS, and here rather than in the browser layer,
    which should know no crystallography.

    The spacing is NOT the naive cubic `a/sqrt(h^2+k^2+l^2)`. A centred
    lattice has planes between the ones the indices name, so the real repeat
    is the FIRST ALLOWED reflection along that direction — fcc allows h,k,l
    all the same parity, bcc allows h+k+l even. That is the whole rule, and
    it is why fcc(100) is `a/2` rather than `a`.
    """

    A_AU = 4.0782

    @pytest.mark.parametrize("plane", ("100", "110", "111"))
    def test_it_agrees_with_a_real_ASE_slab(self, plane):
        """THE check: predicted against measured.

        `bulk_z_period` / `detect_layers` measure this quantity off atoms;
        this predicts it from the constant. They are the same number, so a
        disagreement is a real defect in one of them — and putting both in
        one module is what makes the comparison possible at all.
        """
        import numpy as _np
        from molbuilder.modify import FCC_ORTHOGONAL_CHOICES, _build_ase_slab
        orth = FCC_ORTHOGONAL_CHOICES[plane][0]
        ase = _build_ase_slab("Au", plane, (2, 2, 6), orth, self.A_AU)
        z = _np.asarray(ase.get_positions())[:, 2]
        measured = float(_np.diff(sorted(cellmod.detect_layers(z))).mean())
        predicted = cellmod.interplanar_spacing("fcc", plane, self.A_AU)
        assert predicted == pytest.approx(measured, abs=1e-6)

    def test_the_centring_rule_generalises_beyond_fcc(self):
        """bcc's close-packed plane is (110) where fcc's is (111) — the
        allowed-reflection rule gives both, so a second system is a row in
        one table rather than a second formula."""
        assert cellmod.interplanar_spacing("bcc", "110", 1.0) == \
            pytest.approx(2 ** -0.5)
        assert cellmod.interplanar_spacing("bcc", "100", 1.0) == \
            pytest.approx(0.5)
        assert cellmod.interplanar_spacing("sc", "100", 1.0) == \
            pytest.approx(1.0)

    def test_a_system_with_no_rule_refuses_instead_of_guessing(self):
        """hcp needs c/a and Miller-Bravais indices. Answering it with the
        cubic formula would be a plausible wrong number, which is worse than
        no number."""
        with pytest.raises(ValueError, match="hcp"):
            cellmod.interplanar_spacing("hcp", "001", self.A_AU)

    def test_the_lattice_constant_is_never_defaulted(self):
        """*(user, 2026-09-22: "we should always explicitly require an input.
        We cannot allow none… It's going to be deceiving.")*  Which reference
        a constant came from moves it ~2%, so a silent default makes the
        answer impossible to validate without reading the source."""
        with pytest.raises(TypeError):
            cellmod.interplanar_spacing("fcc", "111")
        for bad in (0.0, -1.0, float("nan")):
            with pytest.raises(ValueError, match="positive length"):
                cellmod.interplanar_spacing("fcc", "111", bad)


# --------------------------------------------------------------------- #
#  The engine offset -- structure-periodicity.md § 6.0                  #
#                                                                       #
#  API-level, on constructed fixtures shaped like the 2026-09-25       #
#  junction: the arithmetic every emitter and every viewer depends on.  #
#  The decks it produces are pinned through the road by the prep tests. #
# --------------------------------------------------------------------- #

#: The 2026-09-25 junction's cell: hexagonal in-plane, so a Cartesian
#: bounding box is wider than a lattice vector.
_HEX = np.array([[8.651, 0.0, 0.0],
                 [4.326, 7.492, 0.0],
                 [0.0, 0.0, 37.065]])


def _junction_like(axis_kind=("periodic", "periodic", "transport")):
    """Four atoms carrying the properties measured on that junction.

    In-plane the fractional spans run 0 … 0.95 while the Cartesian x-extent is
    9.516 Å -- wider than |a| = 8.651 Å -- and the set is lopsided, so the
    Cartesian box's centre (x = 4.758) is not the fractional span's (x =
    6.164): a Cartesian rule leaves the atoms off-centre along a.  Along c the
    leads sit 2.355 Å apart across the seam and the contacts are 2.399 Å --
    wider than the seam, as on the real junction -- and the widest gap of all
    is the device's middle, so a rule that re-wraps at the widest gap cuts the
    device in two.  The two leads are frozen, as a relaxation's are.
    """
    frac_ab = np.array([[0.0, 0.0], [0.95, 0.3], [0.05, 0.95], [0.5, 0.5]])
    xy = frac_ab @ _HEX[:2, :2]
    z = np.array([-17.355, 17.355, -14.956, 14.956])
    return Structure(elements=["Au", "Au", "S", "S"],
                     positions=np.column_stack([xy, z]),
                     cell=_HEX.copy(), axis_kind=axis_kind,
                     regions={FROZEN_LABEL: [0, 1]})


def _fractional_of(frame):
    return np.linalg.solve(frame.cell.T, frame.positions.T).T


def test_the_engine_gets_every_atom_centred_along_every_lattice_vector():
    """Equal margins on both faces of every axis, measured along the lattice
    vectors -- not a Cartesian box, which on this cell says nothing about the
    skewed axis."""
    frac = _fractional_of(cellmod.to_engine(_junction_like()))
    near, far = frac.min(axis=0), 1.0 - frac.max(axis=0)
    assert np.all(near > 0), near
    np.testing.assert_allclose(near, far, atol=1e-9)


def test_the_atoms_move_rigidly_so_a_device_is_never_cut():
    """One translation for every atom, the frozen ones included.

    Re-wrapping at the widest gap would give the far lead a whole lattice
    vector more than the near one and put the cell face through the device.
    And frozen is a constraint on the CALCULATION: the engine holds a frozen
    atom where it sits in the unit cell while the others move (the deck names
    it by index).  It says nothing about where a structure sits while it is
    built, so the offset places a frozen atom in the cell exactly as it places
    every other (user, 2026-09-25)."""
    s = _junction_like()
    assert s.label(FROZEN_LABEL), "the fixture must freeze its leads"
    moved = cellmod.to_engine(s).positions - s.positions
    np.testing.assert_allclose(moved, np.broadcast_to(moved[0], moved.shape),
                               atol=1e-12)


@pytest.mark.parametrize("miss, outside", [(1.6e-5, True), (0.0, False)],
                         ids=["past-the-face", "on-the-face"])
def test_an_atom_past_a_face_is_named_to_a_distance(miss, outside):
    """An origin assigned so the lowest atom sits `miss` Å below the c face:
    the box names it (`cell.atoms_outside`) when it is past the face by a
    DISTANCE (`cell.PLACED_TOL_ANG`), and not when it is on the face.  That
    the deck is written either way is pinned through prep
    (`test_engine_offset_reaches_every_deck.py`).

    Catches a fractional tolerance: it stayed silent about the 2026-09-25
    miss, 1.6e-5 Å, which TranSIESTA stopped on.

    Contract: `model/structure-periodicity.md` § 6.0, check 1; § 6.1a table
    B."""
    s = _junction_like()
    frame = cellmod.to_engine(s)
    lo = int(np.argmin(frame.positions[:, 2]))
    off = frame.applied_offset.copy()
    off[2] -= frame.positions[lo, 2] + miss
    assigned = s.replace(engine_offset=off)
    found = _by_id(assigned, "cell.atoms_outside")
    assert (found is not None) == outside, found
    if outside:
        # The atom named by its index (`model/overview.md` § 2).
        import re
        where = re.compile(rf"c \(transport\): atom index {lo}(?!\d)")
        assert where.search(found.message), found.message
        # Along a transport axis TranSIESTA's own stop is said with it.
        assert "TranSIESTA stops when a lead atom" in found.message, found


def test_where_the_atoms_go_does_not_depend_on_the_axis_kind():
    """The user's point: *"we don't have to have special logic to treat
    isolated, periodic, transport axis_info differently."*  The kinds size a
    box nobody typed; they do not place the atoms in a box that is given."""
    offsets = [cellmod.engine_offset(_junction_like(kinds)) for kinds in (
        ("periodic", "periodic", "transport"),
        ("isolated", "isolated", "isolated"),
        ("periodic", "periodic", "periodic"))]
    for other in offsets[1:]:
        np.testing.assert_allclose(other, offsets[0], atol=1e-12)
