"""The rank rule: how many whole-body motions survive holding atoms still.

``science/normal-modes.md`` § 7 says the rules are checked through the
results.  Tier 1 here needs no quantum chemistry: positions in, a count
and a set of patterns out.  Every row of § 7's table is a system where
a table of cases gets the answer wrong somewhere -- the two collinear
traps (CO2 with both O held, acetylene with both C held) and the
water-dimer over-removal guard are the argument for computing a rank
instead of tabulating one.  Beside it, the modes as a result states them,
from the one assembly both routes call (`engines/vibration.md` § 4.5), and
the vibrational-only thermochemistry as numbers (§ 4.7).
"""
from __future__ import annotations

import numpy as np
import pytest

from molbuilder.spectra.normal_modes import rigid_motions, vibrational_modes
from support.model_vibration import each_first_as_large_is_positive

ISO = ("isolated",) * 3
SLAB = ("periodic", "periodic", "isolated")
WIRE = ("isolated", "isolated", "periodic")
CELL = np.array([[8.0, 0.0, 0.0], [4.0, 6.93, 0.0], [0.0, 0.0, 12.0]])

WATER = np.array([[0.0, 0.0, 0.119],
                  [0.0, 0.757, -0.477],
                  [0.0, -0.757, -0.477]])
CO2 = np.array([[0.0, 0.0, -1.16], [0.0, 0.0, 0.0], [0.0, 0.0, 1.16]])
ARGON = np.array([[0.3, -0.2, 1.0]])
ACETYLENE = np.array([[-1.66, 0.0, 0.0], [-0.60, 0.0, 0.0],
                      [0.60, 0.0, 0.0], [1.66, 0.0, 0.0]])
NH3 = np.array([[0.0, 0.0, 0.11],
                [0.94, 0.0, -0.26],
                [-0.47, 0.81, -0.26],
                [-0.47, -0.81, -0.26]])
SLAB_ATOMS = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.7, 0.0],
                       [0.0, 0.0, 2.4], [2.0, 0.0, 2.4], [1.0, 1.7, 2.4]])
ZIGZAG = np.array([[0.0, 0.5, 0.0], [0.0, -0.5, 1.5], [0.0, 0.5, 3.0],
                   [0.0, -0.5, 4.5]])
STRAIGHT = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [0.0, 0.0, 3.0]])
DIMER = np.vstack([WATER, WATER + np.array([20.0, 0.0, 0.0])])


# system, held, axis_kind, cell, n_rigid -- science/normal-modes.md § 7's table
TABLE = [
    pytest.param(WATER, [], ISO, None, 6, id="water-free"),
    pytest.param(CO2, [], ISO, None, 5, id="co2-straight"),
    pytest.param(ARGON, [], ISO, None, 3, id="lone-atom"),
    pytest.param(WATER, [0], ISO, None, 3, id="water-O-held"),
    pytest.param(WATER, [0, 1], ISO, None, 1, id="water-O-and-H-held"),
    pytest.param(CO2, [0, 2], ISO, None, 0, id="co2-both-O-held-trap"),
    pytest.param(ACETYLENE, [1, 2], ISO, None, 0, id="acetylene-both-C-held-trap"),
    pytest.param(NH3, [1, 2, 3], ISO, None, 0, id="nh3-three-H-held"),
    pytest.param(SLAB_ATOMS, [], SLAB, CELL, 3, id="slab-free"),
    pytest.param(SLAB_ATOMS, [0], SLAB, CELL, 0, id="slab-one-held"),
    pytest.param(ZIGZAG, [], WIRE, CELL, 4, id="wire-keeps-its-own-turn"),
    pytest.param(STRAIGHT, [], WIRE, CELL, 3, id="straight-chain-on-its-axis"),
    pytest.param(DIMER, [0, 1, 2], ISO, None, 0, id="water-dimer-guard"),
]


@pytest.mark.parametrize("positions, held, kinds, cell, expected", TABLE)
def test_the_count_is_the_rank(positions, held, kinds, cell, expected):
    patterns = rigid_motions(positions, held, kinds, cell=cell)
    n_free = len(positions) - len(held)
    assert patterns.shape == (expected, n_free, 3)


@pytest.mark.parametrize("positions, held, kinds, cell, expected", TABLE)
def test_every_pattern_is_rigid_and_moves_no_held_atom(positions, held, kinds,
                                                       cell, expected):
    """The physical property, not the shape of the implementation: a
    returned motion changes no interatomic distance to first order --
    between free atoms, and between a free atom and a held one (which
    does not move).  That is what "whole-body" means, and it is what
    projecting the pattern out of a Hessian relies on."""
    patterns = rigid_motions(positions, held, kinds, cell=cell)
    n = len(positions)
    free = [i for i in range(n) if i not in set(held)]
    for pat in patterns:
        u = np.zeros((n, 3))
        u[free] = pat
        for i in range(n):
            for j in range(i + 1, n):
                d = positions[i] - positions[j]
                assert abs(float(np.dot(d, u[i] - u[j]))) < 1e-9, (
                    f"atoms {i},{j}: the pattern stretches their distance")
    # Orthonormal over the free atoms, so a projector can be built from them.
    flat = patterns.reshape(len(patterns), 3 * len(free))
    assert np.allclose(flat @ flat.T, np.eye(len(patterns)), atol=1e-12)


def test_a_repeating_axis_needs_its_lattice_vector():
    with pytest.raises(ValueError, match="lattice vectors are needed"):
        rigid_motions(ZIGZAG, [], WIRE)


def _spring_hessian(positions, k=1.0):
    """Pair springs between every pair, at rest at this geometry, so the
    energy is exactly invariant under every whole-body motion the
    geometry permits and the Hessian is otherwise positive -- with ``k``
    one constant for every pair, or each pair's own, ``k(i, j)`` (a negative
    one a curvature downhill, an imaginary mode)."""
    n = len(positions)
    H = np.zeros((n, n, 3, 3))
    for i in range(n):
        for j in range(i + 1, n):
            d = positions[i] - positions[j]
            r = d / np.linalg.norm(d)
            blk = (k(i, j) if callable(k) else k) * np.outer(r, r)
            H[i, j] -= blk
            H[j, i] -= blk
            H[i, i] += blk
            H[j, j] += blk
    return H


@pytest.mark.parametrize("positions, held, kinds, cell, n_rigid", [
    p for p in TABLE if p.id not in ("lone-atom",)])
def test_what_is_reported_is_what_is_left(positions, held, kinds, cell,
                                          n_rigid):
    """R2, R3, R4 and § 7's acceptance test on one Hessian: exactly
    3 n_free - n_rigid modes come out, none of them is a removed motion
    (zero component along every pattern, in the mass metric), no
    spurious negative curvature appears, and each mode carries the
    canonical normalisation sum m |L|^2 = 1."""
    masses = np.linspace(1.0, 16.0, len(positions))
    H = _spring_hessian(positions)
    lam, modes, patterns = vibrational_modes(H, masses, positions, held,
                                             kinds, cell=cell)
    n_free = len(positions) - len(held)
    assert len(patterns) == n_rigid
    assert lam.shape == (3 * n_free - n_rigid,)
    assert modes.shape == (3 * n_free - n_rigid, n_free, 3)
    assert lam.min() > -1e-10
    free = [i for i in range(len(positions)) if i not in set(held)]
    sqm = np.sqrt(masses[free])
    for L in modes:
        assert abs(float((masses[free] * (L ** 2).sum(axis=1)).sum()) - 1.0) < 1e-10
        for pat in patterns:
            v = (pat * sqm[:, None]).reshape(-1)
            v /= np.linalg.norm(v)
            assert abs(float(np.dot((L * sqm[:, None]).reshape(-1), v))) < 1e-9


def test_the_free_case_is_the_held_case_with_nothing_held():
    """One path, not two: holding no atom must reproduce the free
    calculation exactly -- same count, same eigenvalues."""
    masses = np.array([15.999, 1.008, 1.008])
    H = _spring_hessian(WATER)
    lam_free, _, pats_free = vibrational_modes(H, masses, WATER, [], ISO)
    lam_none, _, pats_none = vibrational_modes(H, masses, WATER, (), ISO)
    assert len(pats_free) == len(pats_none) == 6
    assert np.allclose(lam_free, lam_none, atol=0, rtol=0)


# --------------------------------------------------------------------- #
#  The modes as a result states them, one assembly for both routes      #
# --------------------------------------------------------------------- #

#: A MODEL "ENGINE": springs at rest by the pair's elements, the H-H ones
#: pulling downhill -- so the model holds imaginary modes beside real ones --
#: on an ammonia drawn without symmetry, no two modes degenerate, its
#: coordinates carrying digits as a relaxation's do.
_NH3_SPRINGS = {frozenset(("N", "H")): 0.5, frozenset(("H",)): -0.02}
_NH3_ASKEW = [[0.0123, -0.0217, 0.1134], [0.9412, 0.0331, -0.2617],
              [-0.4689, 0.8123, -0.2571], [-0.4733, -0.8091, -0.2652]]


def _springs_on(structure):
    """The model's second-derivative table for ``structure`` in the order it
    lists its atoms -- as an engine computes the order it is handed."""
    el = structure.elements
    return _spring_hessian(np.asarray(structure.positions, dtype=float),
                           k=lambda i, j: _NH3_SPRINGS[frozenset((el[i],
                                                                  el[j]))])


def test_both_routes_state_one_record_of_the_modes_in_the_user_order():
    """CONTRACT: `engines/vibration.md` § 4.5, *The steps after it, from one
    assembly both routes call* -- the assembly as the PySCF script calls it
    (the user order, no record) and the SIESTA finish's analysis
    (`vibrational_analysis`, § 5.5) on the held-first copy prep renders
    (`transport.sort.sort_by`, § 5.2) with that copy's record, state one
    record: the same free list, modes -- each mode's sign by the one rule,
    so one block states one sign in whichever order it was computed --
    removed motions and
    force constants, every row in the user order (I7; the order independence
    closing § 4.5);
    the finish's thermochemistry counts the motions the assembly removed
    (`n_rigid_removed`, § 4.7).  And what the record states (§ 6.2-6.4):
    each wavenumber sign(λ)·√|λ|·5140.487; imaginary exactly where negative;
    the display form the canonical rescaled to a largest component of 1;
    ``len(modes) = 3 n_free - count``; the force constants the free-free
    block, (a, α, b, β), both atom axes in ``free_atom_idxs``' order; no
    strength, no probe.

    THE SILENT FAILURES: a mode's imaginary flag other than its wavenumber's
    sign (a real mode flagged imaginary is left out of the thermochemistry,
    its amplitudes unstated); a display form not rescaled (the animation's
    amplitude off by a per-mode factor); the finish's thermochemistry told
    of no removed motion (``n_rigid_removed`` 0 beside a count of 3).  Loud
    on the road, and so here: the finish naming its free atoms by the deck's
    order -- the record refuses a free list that overlaps its held one
    (§ 6.2).  The test suite's CO2 on SIESTA keeps its free atoms in the
    user order among themselves, as every held-first copy does, so the rows'
    values are the same in both orders and only their indices tell the
    routes apart -- what this checks without an engine.  The script's own
    lines after its call -- the rigid count its thermochemistry states, the
    signed omega its full RRHO takes -- are the PySCF end-to-end tests'
    (`tests/test_vibration_e2e.py`:
    `test_water_with_its_oxygen_held_reports_three_vibrations`, its
    ``n_rigid_removed``; `test_water_runs_the_whole_loop_and_the_viewer_can_load_it`,
    the full RRHO's zero-point energy)."""
    from molbuilder.atom_permutation import SORT_HELD_FIRST
    from molbuilder.chemistry import atomic_mass
    from molbuilder.spectra.results import result_modes
    from molbuilder.spectra.siesta_vibration import GEOMETRY_NOTE
    from molbuilder.spectra.vibrational_analysis import vibrational_analysis
    from molbuilder.structure import FROZEN_LABEL, Structure
    from molbuilder.transport.sort import sort_by

    user = Structure(elements=["N", "H", "H", "H"], positions=_NH3_ASKEW,
                     regions={FROZEN_LABEL: [2]})
    copy = sort_by(user, SORT_HELD_FIRST).structure
    assert copy.elements[0] == "H" and copy.frozen_atoms == [0]

    def masses(structure):
        return [atomic_mass(e) for e in structure.elements]

    free = [0, 1, 3]
    H = _springs_on(user)

    def states_the_record(got):
        """What a record states of its modes (§ 6.2-6.4), on either route."""
        assert got.free_atom_idxs == free
        modes, count = got.modes, got.removed_motions["count"]
        assert len(got.removed_motions["patterns"]) == count == 3
        assert len(modes) == 3 * len(free) - count
        assert [m.index_1based for m in modes] == list(
            range(1, len(modes) + 1))
        nu = [m.frequency_cm1 for m in modes]
        assert [m.has_imag for m in modes] == [f < 0 for f in nu]
        assert any(m.has_imag for m in modes) and not all(
            m.has_imag for m in modes)
        assert each_first_as_large_is_positive(
            [m.eigenvector_canonical for m in modes])
        for m in modes:
            L = np.asarray(m.eigenvector_canonical)
            np.testing.assert_allclose(m.eigenvector_display,
                                       L / np.abs(L).max(), atol=1e-15)
            assert (m.raman_activity_a4_amu, m.ir_intensity_km_mol,
                    m.electronic_structure) == (None, None, None)
        expected = np.einsum("abij->aibj", H[np.ix_(free, free)])
        np.testing.assert_allclose(got.hessian_eh_per_bohr2, expected,
                                   atol=1e-12)

    # THE ASSEMBLY AS THE PySCF SCRIPT CALLS IT (the user order, no record)
    # -- and what the script reads after it: the eigenvalues its wavenumbers
    # are the signed square roots of, the canonical modes as one array.
    pyscf_route = result_modes(_springs_on(user), masses(user),
                               user.positions, user.frozen_atoms, ISO)
    states_the_record(pyscf_route)
    # NO RECORD, NO REORDER (§ 4.5): each free atom's row where the one path
    # put it, the mode turned over where the sign rule asks -- the rows the
    # script's infrared and Raman derivatives, taken over the same free
    # atoms, meet atom for atom.
    _, path_rows, _ = vibrational_modes(_springs_on(user), masses(user),
                                        user.positions, user.frozen_atoms,
                                        ISO)
    for stated, path in zip(pyscf_route.eigenvectors_canonical, path_rows):
        assert (np.array_equal(stated, path)
                or np.array_equal(stated, -path))
    lam = np.asarray(pyscf_route.eigenvalues)
    assert [m.frequency_cm1 for m in pyscf_route.modes] == pytest.approx(
        list(np.sign(lam) * np.sqrt(np.abs(lam)) * 5140.487), rel=1e-6)
    for k, m in enumerate(pyscf_route.modes):
        np.testing.assert_array_equal(m.eigenvector_canonical,
                                      pyscf_route.eigenvectors_canonical[k])

    # THE SIESTA FINISH'S: its analysis on the held-first copy, the copy's
    # order record beside it -- its thermochemistry counting the motions the
    # assembly removed.
    siesta_route = vibrational_analysis(
        _springs_on(copy), masses(copy), copy.positions, copy.elements,
        copy.frozen_atoms, axis_kind=ISO, permutation=copy.atom_order,
        structure=user.to_dict(view=False), engine="siesta",
        geometry_note=GEOMETRY_NOTE, temperature_K=298.15)
    states_the_record(siesta_route)
    assert (siesta_route.thermo["n_rigid_removed"]
            == siesta_route.removed_motions["count"])

    # ONE RECORD, both routes: the modes, each in one direction; the removed
    # motions as the space they span.
    assert [m.frequency_cm1 for m in siesta_route.modes] == pytest.approx(
        [m.frequency_cm1 for m in pyscf_route.modes], rel=1e-12)
    for a, b in zip(pyscf_route.modes, siesta_route.modes):
        assert a.has_imag is b.has_imag
        np.testing.assert_allclose(b.eigenvector_canonical,
                                   a.eigenvector_canonical, atol=1e-12)
        np.testing.assert_allclose(b.eigenvector_display,
                                   a.eigenvector_display, atol=1e-12)
    spans = [np.asarray(r.removed_motions["patterns"]).reshape(3, -1)
             for r in (pyscf_route, siesta_route)]
    np.testing.assert_allclose(spans[0].T @ spans[0], spans[1].T @ spans[1],
                               atol=1e-12)
    np.testing.assert_allclose(siesta_route.hessian_eh_per_bohr2,
                               pyscf_route.hessian_eh_per_bohr2, atol=1e-12)


# --------------------------------------------------------------------- #
#  Each mode in one direction -- the sign rule (§ 4.5)                  #
# --------------------------------------------------------------------- #

def _water_springs(stiffer_oh: float = 0.0, listed=(0, 1, 2)):
    """A water of springs (`support.model_vibration.model_springs`), its two
    hydrogens mirroring each other -- the first O-H spring ``stiffer_oh``
    stiffer, as a grid or a mesh breaks a symmetry -- its atoms listed in
    the order ``listed``: each mode's rows, in that order."""
    from support.model_vibration import model_springs
    order = list(listed)
    at = {atom: place for place, atom in enumerate(order)}
    k = 500.0                                                     # N/m
    water = model_springs(
        WATER[order], [(at[0], at[1], k * (1.0 + stiffer_oh)),
                       (at[0], at[2], k), (at[1], at[2], k)],
        np.array([15.999, 1.008, 1.008])[order],
        elements=tuple(np.array(["O", "H", "H"])[order]))
    return [m.eigenvector_canonical_per_amu12 for m in water.modes]


def _carried_methanol_with_its_hydroxyl_deuterated(tree):
    from molbuilder.postprocess import vibration
    from support.model_vibration import M_D
    from support.real_runs import carried
    v = vibration(carried(tree, "methanol") / "01_freq" / "run-0")
    return [m.eigenvector_canonical_per_amu12
            for m in v.with_masses({5: M_D}).modes]


#: EVERY ROUTE THAT MAKES MODES beside the two the record test runs on a
#: model with no symmetry (above), a row each (§ 4.5): the one assembly on a
#: water, whose mirror makes two components equal and opposite, in either
#: listing of its hydrogens; and the path run again on a stored block at
#: other masses (`Vibration.with_masses`), on the carried PySCF methanol.
_ROUTES = {
    "the assembly, a mirrored water": lambda tree: _water_springs(),
    "the assembly, the water's hydrogens listed the other way":
        lambda tree: _water_springs(listed=(0, 2, 1)),
    "at other masses, the carried methanol's hydroxyl a D":
        _carried_methanol_with_its_hydroxyl_deuterated,
}


@pytest.mark.parametrize("route", list(_ROUTES))
def test_each_mode_is_stated_in_one_direction(route,
                                              isolated_projects_root):
    """`engines/vibration.md` § 4.5, *Each mode's sign, one rule*: every
    route that makes modes states each one with the first of its
    components, atom by atom in the person's order, x, y, z, within 1 % of
    its largest positive -- the water's mirrored hydrogens, equal and
    opposite in its symmetric stretch, settled by which the person lists
    first.  THE SILENT FAILURE: a mode turned over from one run to
    the next as the diagonalisation's last digits fall, and every signed
    number taken along it -- a bond's change per unit Q, a level's slope,
    which snapshot stands at +Q -- turned over with it."""
    assert each_first_as_large_is_positive(
        _ROUTES[route](isolated_projects_root))


@pytest.mark.parametrize("stiffer_oh", [1e-4, -1e-4, 9e-3, -9e-3])
def test_a_symmetry_broken_in_the_last_digits_turns_no_mode(stiffer_oh):
    """`engines/vibration.md` § 4.5: components a symmetry makes equal and
    the numbers do not quite -- the water's first O-H spring stiffer or
    softer by 1e-4, which puts its mirrored hydrogens' deciding components
    4e-5 apart, as a grid breaks the carried methanol's mirror, and by
    9e-3, which puts them 4e-3 apart, as the carried CO2's 500 Ry mesh
    breaks its oxygens' -- count as equally large, so each mode points as
    the symmetric water's does.  THE SILENT FAILURE: the larger of two
    mirrored components deciding a mode's direction, so the mesh or the
    grid turns it over."""
    for stated, mirrored in zip(_water_springs(stiffer_oh),
                                _water_springs()):
        cosine = float(np.sum(stated * mirrored)
                       / (np.linalg.norm(stated) * np.linalg.norm(mirrored)))
        assert cosine > 0.9, cosine


def test_the_classes_at_a_share_take_the_files_mode_rows_and_name_what_else():
    """CONTRACT: `engines/vibration.md` § 6.6 -- the classes at another
    share are asked of a result's mode rows as the file states them
    (`postprocess.activity_classes(modes, activity_share=)`), the one
    keyword every script door takes; a vibration's `Mode`, which states no
    strength, is refused by name, naming the views that hold one, and a row
    stating no frequency -- whose sign says whether the mode is real -- in
    the same words, naming the rows.  THE SILENT FAILURES: an
    AttributeError about ``get`` from inside molbuilder where a person
    handed the modes they compute with; a bare KeyError
    ``'frequency_cm1'`` where they handed rows kept for their strengths."""
    from molbuilder.chemistry import atomic_mass
    from molbuilder.postprocess import activity_classes
    from molbuilder.spectra.siesta_vibration import GEOMETRY_NOTE
    from molbuilder.spectra.vibrational_analysis import vibrational_analysis
    from molbuilder.structure import Structure
    user = Structure(elements=["N", "H", "H", "H"], positions=_NH3_ASKEW,
                     frozen_atoms=[2])
    r = vibrational_analysis(
        _springs_on(user), [atomic_mass(e) for e in user.elements],
        user.positions, user.elements, user.frozen_atoms, axis_kind=ISO,
        structure=user.to_dict(view=False), engine="siesta",
        geometry_note=GEOMETRY_NOTE, temperature_K=298.15)
    rows = r.to_dict()["modes"]
    assert [c["activity_class"] for c in activity_classes(
        rows, activity_share=0.01)] == [m["activity_class"] for m in rows]
    with pytest.raises(TypeError, match="takes a result's mode rows.*"
                                        "infrared_view and raman_view"):
        activity_classes(r.vibration().modes)
    # A ROW STATING NO FREQUENCY -- one a person kept the strengths of --
    # refused in the same words, the row named.
    kept = [rows[0], {k: rows[1][k] for k in ("ir_intensity_km_mol",
                                               "raman_activity_a4_amu")}]
    with pytest.raises(TypeError, match="takes a result's mode rows.*"
                                        "row 2 of those given states no "
                                        "frequency_cm1"):
        activity_classes(kept, activity_share=0.01)


# --------------------------------------------------------------------- #
#  The vibrational-only thermochemistry, as numbers (§ 4.7)              #
# --------------------------------------------------------------------- #

#: CODATA 2018, written here so the expectation does not borrow the
#: product's own constants: cm-1 per hartree, and Boltzmann's constant in
#: cm-1/K and in hartree/K.
_CM1_PER_EH, _KB_CM1, _KB_EH = 219474.6313632, 0.695034800, 3.166811563e-6


@pytest.mark.parametrize("freq_cm1, temperature_k", [
    (1000.0, 298.15), (281.0, 298.15), (3000.0, 1500.0)])
def test_one_modes_thermochemistry_is_the_harmonic_oscillators(
        freq_cm1, temperature_k):
    """SCIENCE (`testing.md` § 3b, the one exception): `engines/vibration.md`
    § 4.7, the vibrational-only block -- the harmonic sums of the modes
    given, above the electronic energy, no kT -- for ONE mode is the
    textbook oscillator: ZPE = hν/2, U = hν/(e^x − 1), S = k[x/(e^x − 1) −
    ln(1 − e^−x)] with x = hν/kT, H = ZPE + U, G = H − TS.  Rows at a
    mode near room temperature's kT, below it (the shared CO2's bend,
    281 cm-1, where U and S are largest), and hot.

    THE SILENT FAILURES: a wrong unit factor scaling every term, a sign
    slipped in the entropy's logarithm, kT added as for a gas -- every
    SIESTA vibration's and every held PySCF vibration's thermochemistry
    wrong, with the e2e checking only that the page's bars equal the file."""
    from molbuilder.spectra.normal_modes import vibrational_only_thermo
    w = freq_cm1 / _CM1_PER_EH
    x = freq_cm1 / (_KB_CM1 * temperature_k)
    zpe = w / 2
    u = w / np.expm1(x)
    s = _KB_EH * (x / np.expm1(x) - np.log1p(-np.exp(-x)))
    got = vibrational_only_thermo([freq_cm1], [False], temperature_k,
                                  e_ref_eh=None, n_rigid=0, why="a test")
    assert got["regime"] == "vibrational-only"
    assert got["zpe_eh"] == pytest.approx(zpe, rel=1e-6)
    assert got["h_eh"] == pytest.approx(zpe + u, rel=1e-6)
    assert got["s_eh_k"] == pytest.approx(s, rel=1e-6)
    assert got["g_eh"] == pytest.approx(zpe + u - temperature_k * s,
                                        rel=1e-6)


def test_a_thermochemistry_row_is_read_by_its_names():
    """CONTRACT: `engines/vibration.md` § 4.7, § 6.2 -- the grid's one
    assembly (`normal_modes.thermo_grid`, both regimes': the vibrational-only
    one and the PySCF script's full RRHO) reads each temperature's row by the
    names of the grid's keys, whatever order the row lists them in, and
    refuses a row that names them otherwise -- the five numbers by position
    among them, both sets named.  THE SILENT FAILURE: a row whose enthalpy
    and entropy are listed the other way round stored under each other's
    names, every curve of the grid and the headline wrong with no refusal."""
    from molbuilder.spectra.normal_modes import THERMO_GRID_KEYS, thermo_grid
    row = {"g_eh": -0.5, "s_eh_k": 2e-5, "h_eh": 0.25, "u_vib_eh": 0.0625,
           "zpe_eh": 0.125}
    grid = thermo_grid([298.15, 500.0], lambda T: row)
    assert grid == {"temperatures_K": [298.15, 500.0],
                    **{key: [row[key]] * 2 for key in THERMO_GRID_KEYS[1:]}}
    with pytest.raises(ValueError, match=r"names \[.*\]; a grid's row names "
                                         r"\['g_eh', 'h_eh', 's_eh_k', "
                                         r"'u_vib_eh', 'zpe_eh'\]"):
        thermo_grid([298.15], lambda T: (0.125, 0.0625, 0.25, 2e-5, -0.5))


def test_an_imaginary_mode_is_left_out_and_counted():
    """§ 4.7: the imaginary ones "have no partition function and whose count
    is stated, never dropped in silence" -- a mode marked imaginary adds
    nothing to the sums and is counted."""
    from molbuilder.spectra.normal_modes import vibrational_only_thermo
    one = vibrational_only_thermo([1000.0], [False], 298.15, n_rigid=0,
                                  why="a test")
    two = vibrational_only_thermo([1000.0, 50.0], [False, True], 298.15,
                                  n_rigid=0, why="a test")
    assert two["n_imag_excluded"] == 1 and one["n_imag_excluded"] == 0
    assert (two["zpe_eh"], two["s_eh_k"]) == (one["zpe_eh"], one["s_eh_k"])
