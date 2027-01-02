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
from molbuilder.structure import FROZEN_FOR_SPECTRUM_LABEL, FROZEN_LABEL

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
    (the user order, no record) and the SIESTA result writer's analysis
    (`vibrational_analysis`, § 5.5) on the held-first copy prep renders
    (`transport.sort.sort_by`, § 5.2) with that copy's record, state one
    record: the same free list, modes -- each mode's sign by the one rule,
    so one block states one sign in whichever order it was computed --
    removed motions and
    force constants, every row in the user order (I7; the order independence
    closing § 4.5);
    the result writer's thermochemistry counts the motions the assembly removed
    (`n_rigid_removed`, § 4.7).  And what the record states (§ 6.2-6.4):
    each wavenumber sign(λ)·√|λ|·5140.487; imaginary exactly where negative;
    the display form the canonical rescaled to a largest component of 1;
    ``len(modes) = 3 n_free - count``; the force constants the free-free
    block, (a, α, b, β), both atom axes in ``free_atom_idxs``' order; no
    strength, no probe.

    THE SILENT FAILURES: a mode's imaginary flag other than its wavenumber's
    sign (a real mode flagged imaginary is left out of the thermochemistry,
    its amplitudes unstated); a display form not rescaled (the animation's
    amplitude off by a per-mode factor); the result writer's thermochemistry told
    of no removed motion (``n_rigid_removed`` 0 beside a count of 3).  Loud
    on the road, and so here: the result writer naming its free atoms by the deck's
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
    assert copy.elements[0] == "H" and copy.label(FROZEN_LABEL) == [0]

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
                               user.positions, user.held_atoms(for_spectrum=True), ISO,
                               species=user.elements)
    states_the_record(pyscf_route)
    # NO RECORD, NO REORDER (§ 4.5): each free atom's row where the one path
    # put it, the mode turned over where the sign rule asks -- the rows the
    # script's infrared and Raman derivatives, taken over the same free
    # atoms, meet atom for atom.
    _, path_rows, _ = vibrational_modes(_springs_on(user), masses(user),
                                        user.positions,
                                        user.held_atoms(for_spectrum=True),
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
        copy.held_atoms(for_spectrum=True), axis_kind=ISO,
        permutation=copy.atom_order,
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
                     regions={FROZEN_LABEL: [2]})
    r = vibrational_analysis(
        _springs_on(user), [atomic_mass(e) for e in user.elements],
        user.positions, user.elements, user.held_atoms(for_spectrum=True),
        axis_kind=ISO,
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


def _pyramid(**kwargs):
    from support.model_vibration import springs_pyramid
    return springs_pyramid(**kwargs)


#: EACH ROW: the pyramid as a run leaves it -- an isotope given as a person
#: gives it, through `with_masses` -- and the sets the structure's symmetry
#: makes, by their sizes, each set's spread under the cm-1 given.
_SET_CASES = {
    "the pyramid, exact": (dict(), (2, 2), 1e-6),
    "one N-H spring stiffer by 1e-3, as a mesh breaks an axis": (
        dict(stiffer_nh=1e-3), (2, 2), 5.0),
    "one N-H spring stiffer by 1e-2, a pair split by 10 cm-1": (
        dict(stiffer_nh=1e-2), (2, 2), 11.0),
    "one N-H spring 3 % stiffer, beyond any calculation's noise": (
        dict(stiffer_nh=3e-2), (2, 3), 200.0),
    "the nitrogen 15N, the axis kept": (
        dict(isotopes={0: 15.0001088989}), (2, 2), 1e-6),
    "one hydrogen 0.003 A off, as a relaxation leaves it": (
        dict(moved_ang=0.003), (2, 2), 5.0),
    "one hydrogen a deuterium, the axis gone": (
        dict(isotopes={1: 2.01410177812}), (), 0.0),
    "one hydrogen under its own label, its basis making its spring 3 % "
    "stiffer": (dict(stiffer_nh=3e-2, elements=("N", "H1", "H", "H")),
                (), 0.0),
}


#: A PYRAMID IN A HEXAGONAL CELL, two axes repeating -- its threefold axis
#: the cell's, its three mirrors through the hydrogens one the lattice's:
#: centred, written across a cell face as a builder wraps it, and with a
#: relaxation's leftover on every atom.
def _pyramid_in_a_cell(shift_ang, noise_ang=0.0):
    t = np.radians(68.0)
    r = np.array([[0.0, 0.0, 0.0]] + [[np.sin(t) * np.cos(2 * np.pi * k / 3),
                                       np.sin(t) * np.sin(2 * np.pi * k / 3),
                                       -np.cos(t)] for k in range(3)]) * 1.012
    cell = np.array([[10.0, 0.0, 0.0], [5.0, 5.0 * np.sqrt(3.0), 0.0],
                     [0.0, 0.0, 20.0]])
    r = r + np.array([shift_ang, 0.0, 10.0])
    frac = r @ np.linalg.inv(cell)
    frac[:, :2] -= np.floor(frac[:, :2])
    r = frac @ cell + np.random.default_rng(7).normal(0.0, noise_ang, r.shape)
    return r, cell


@pytest.mark.parametrize("shift_ang, noise_ang", [
    (5.0, 0.0), (0.3, 0.0), (0.3, 2e-4), (0.3, 2e-3)])
def test_a_structure_in_a_cell_has_its_operations_however_written(
        shift_ang, noise_ang):
    """`engines/vibration.md` § 4.5, item 1: the structure's operations are
    found whatever the cell's wrap and a relaxation's leftover -- a
    pyramid in a hexagonal cell (two axes repeating), centred, written
    across a cell face, its atoms off by a relaxation's 2e-4 A and 2e-3 A:
    its six operations every time, each mapping the lattice onto itself.
    THE SILENT FAILURE: an adsorbate written across a face, or left a
    little off by its relaxation, stating no degenerate set."""
    from molbuilder.spectra.normal_modes import symmetry_operations
    r, cell = _pyramid_in_a_cell(shift_ang, noise_ang)
    ops = symmetry_operations(r, [14.007, 1.008, 1.008, 1.008], [],
                              ("periodic", "periodic", "isolated"), cell=cell,
                              species=["N", "H", "H", "H"])
    assert len(ops) == 6


@pytest.mark.parametrize("case", list(_SET_CASES))
def test_the_degenerate_sets_are_the_structures_symmetrys(case):
    """`engines/vibration.md` § 4.5, *Modes of one frequency*: two modes are
    one set where an operation of the structure -- each atom on an atom of
    its mass, within 0.01 A -- mixes them by more than 0.2; the pyramid's
    threefold axis makes two pairs, at one frequency each, the two other
    modes alone; a spring the mesh makes stiffer splits a pair's
    frequencies, never the set -- by 10 cm-1 at a hundredth, more than any
    frequency tolerance that keeps two different modes apart; an atom a
    relaxation leaves 0.003 A off keeps it; a nitrogen 15N keeps the axis;
    a deuterium on one hydrogen takes the axis and every set away, and so
    does a hydrogen the engine is handed under a label of its own, its basis
    set another and its spring 3 % stiffer -- where the same force constants
    under no label of its own make one set of three; force
    constants breaking the axis far beyond a calculation's noise (one
    spring 3 % stiffer) mix a pair with a third mode, one set, its spread
    said.  THE SILENT FAILURE: a set read from how close two frequencies
    came out -- a pair the mesh split missed, two different modes the
    calculation put close together marked as one."""
    kwargs, sizes, spread = _SET_CASES[case]
    kwargs = dict(kwargs)
    isotopes = kwargs.pop("isotopes", None)
    v = _pyramid(**kwargs)
    if isotopes:
        v = v.with_masses(isotopes)
    sets = v.degenerate_sets
    assert tuple(len(s.modes) for s in sets) == sizes
    assert all(s.spread_cm1 < spread for s in sets)
    alone = set(range(1, len(v.modes) + 1)) - {k for s in sets
                                                for k in s.modes}
    assert all(v.mode(k).degenerate_partners == () for k in alone)
    for s in sets:
        nu = [v.mode(k).frequency_cm1 for k in s.modes]
        assert s.frequency_cm1 == pytest.approx(sum(nu) / len(nu))
        assert v.mode(s.modes[0]).degenerate_partners == s.modes[1:]


def _metric_rows(v, numbers):
    """The modes ``numbers`` as rows in the mass metric, ``sqrt(m) L``."""
    root = np.sqrt(np.asarray(v.masses_amu)[list(v.free_atom_idxs)])[:, None]
    return np.array([(np.asarray(v.mode(k).eigenvector_canonical_per_amu12)
                      * root).ravel() for k in numbers])


def test_a_set_turned_is_the_same_set_at_its_frequency():
    """`engines/vibration-record.md` § 6, `with_set_turned`: a pair given
    the first combination's coefficients is replaced by two modes
    orthonormal in the mass metric, the first those coefficients' and
    spanning what the pair spans, each at the pair's frequency, every other
    mode untouched, the set's spread the calculation's, and the turn stated
    in `mode_coefficients` -- a full rotation the same, and two turns the
    one turn by their product.  THE SILENT FAILURE: a turned member off the
    set's span, or no longer normalised, its every derived number wrong; a
    second turn taken as if it were the only one."""
    v = _pyramid(stiffer_nh=1e-3)
    pair = v.degenerate_sets[0]
    before = _metric_rows(v, pair.modes)
    for rotation in ([1.0, 2.0], [[0.6, 0.8], [-0.8, 0.6]]):
        t = v.with_set_turned(pair.modes, rotation)
        after = _metric_rows(t, pair.modes)
        np.testing.assert_allclose(after @ after.T, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(after.T @ after, before.T @ before,
                                   atol=1e-12)
        rows = [k - 1 for k in pair.modes]
        R = t.mode_coefficients[np.ix_(rows, rows)]
        np.testing.assert_allclose(after, R @ before, atol=1e-12)
        if np.ndim(rotation) == 1:
            np.testing.assert_allclose(R[0], np.array(rotation)
                                       / np.linalg.norm(rotation))
        for k in pair.modes:
            assert abs(t.mode(k).frequency_cm1 - pair.frequency_cm1) \
                <= pair.spread_cm1
        # THE SET AS DIAGONALISED: its spread the calculation's, kept.
        assert t.degenerate_sets == v.degenerate_sets
        for m in v.modes:
            if m.index_1based not in pair.modes:
                np.testing.assert_array_equal(
                    t.mode(m.index_1based).eigenvector_canonical_per_amu12,
                    m.eigenvector_canonical_per_amu12)
    # A TURN AND A SCALE, in either order, one vibration.
    a = v.with_set_turned(pair.modes, [1.0, 2.0]).with_frequency_scale(0.96)
    b = v.with_frequency_scale(0.96).with_set_turned(pair.modes, [1.0, 2.0])
    assert [m.frequency_cm1 for m in a.modes] == pytest.approx(
        [m.frequency_cm1 for m in b.modes], rel=1e-12)
    # OTHER MASSES START AFRESH: a new diagonalisation, no turn kept.
    fresh = v.with_set_turned(pair.modes, [1.0, 2.0]).with_masses(
        {0: 15.0001088989})
    assert np.array_equal(fresh.mode_coefficients, np.eye(len(v.modes)))
    # A TURN DROPS AN ALIGNMENT, no longer its modes'.
    assert v.aligned_to(v).with_set_turned(pair.modes,
                                           [1.0, 2.0]).alignment is None
    # TURNS COMPOUND: a turn by R1 then by R2 is the turn by R2 R1 -- its
    # coefficients, its patterns and its frequencies, sum_c C_jc^2 lambda_c
    # on the modes as diagonalised.
    rows = np.ix_(pair.positions, pair.positions)
    once = v.with_set_turned(pair.modes, [1.0, 2.0])
    R2 = np.array([[0.6, 0.8], [-0.8, 0.6]])
    twice = once.with_set_turned(pair.modes, R2.tolist())
    product = R2 @ once.mode_coefficients[rows]
    np.testing.assert_allclose(twice.mode_coefficients[rows], product,
                               atol=1e-12)
    by_product = v.with_set_turned(pair.modes, product.tolist())
    np.testing.assert_allclose(_metric_rows(twice, pair.modes),
                               _metric_rows(by_product, pair.modes),
                               atol=1e-12)
    assert [twice.mode(k).frequency_cm1 for k in pair.modes] == pytest.approx(
        [by_product.mode(k).frequency_cm1 for k in pair.modes], rel=1e-12)


#: EACH ROW: the totals' arguments a script gives wrongly, and what is said.
_TOTALS_REFUSED = {
    "values a list": (lambda v: ([1.0] * len(v.modes), v.degenerate_sets),
                      r"values are a mapping \{mode number: a number\}"),
    "sets a list of mode numbers": (
        lambda v: ({m.index_1based: 1.0 for m in v.modes}, [(2, 3)]),
        r"sets are a vibration's degenerate sets \(v.degenerate_sets\)"),
    "a value no number": (
        lambda v: ({m.index_1based: "x" for m in v.modes}, v.degenerate_sets),
        r"the values of modes 2 and 3 are numbers"),
}


def test_a_sets_total_is_the_same_in_every_turn():
    """`engines/vibration.md` § 4.5, `engines/vibration-record.md` § 6,
    `degenerate_set_totals`: a set's total of a squared strength -- each
    mode's dipole change along x squared, the dipole a fixed charge on each
    atom -- is the sum of its members' and the same in every turn of the
    set, where each member's is the turn's; a set with a member the values
    do not state is left out.  THE SILENT FAILURE: a polarized intensity of
    one member read as the set's, which a turn the eigensolver chose
    moves."""
    from molbuilder.postprocess import degenerate_set_totals
    v = _pyramid()
    charges = np.array([-0.9, 0.3, 0.3, 0.3])[list(v.free_atom_idxs)]

    def along_x_squared(w):
        return {m.index_1based: float(charges @ np.asarray(
            m.eigenvector_canonical_per_amu12)[:, 0]) ** 2 for m in w.modes}
    totals = degenerate_set_totals(along_x_squared(v), v.degenerate_sets)
    assert [g for g, _ in totals] == [s.modes for s in v.degenerate_sets]
    for g, total in totals:
        assert total == pytest.approx(sum(along_x_squared(v)[k] for k in g))
    pair = v.degenerate_sets[0].modes
    turned = v.with_set_turned(pair, [[0.6, 0.8], [-0.8, 0.6]])
    each = along_x_squared(turned)
    assert [each[k] for k in pair] != pytest.approx(
        [along_x_squared(v)[k] for k in pair], abs=1e-6)
    again = degenerate_set_totals(each, turned.degenerate_sets)
    assert [g for g, _ in again] == [g for g, _ in totals]
    assert [t for _, t in again] == pytest.approx([t for _, t in totals],
                                                  rel=1e-12)
    assert degenerate_set_totals({pair[0]: 1.0}, v.degenerate_sets) == ()


@pytest.mark.parametrize("case", list(_TOTALS_REFUSED))
def test_totals_given_wrongly_are_refused_by_name(case):
    """`engines/vibration-record.md` § 6, `degenerate_set_totals`: values
    that are no mapping, sets that are no vibration's, a value that is no
    number -- each refused by name.  THE SILENT FAILURE: a list of numbers
    summed by position, or a pair of numbers taken as a set."""
    from molbuilder.postprocess import degenerate_set_totals
    make, words = _TOTALS_REFUSED[case]
    with pytest.raises(ValueError, match=words):
        degenerate_set_totals(*make(_pyramid()))


def test_a_modes_unscaled_frequency_is_said_as_whose_it_is():
    """`engines/vibration-frames.md` § 5.1, ``set_apart_modes``: in a motion
    of a vibration whose pair was turned, at a scale, a mode set apart says
    its unscaled frequency as the result's where the turn left it its own,
    and as its combination's where the turn made it of several.  THE SILENT
    FAILURE: a mode the result states named a combination, because another
    mode of the vibration is one."""
    from molbuilder.postprocess import states
    v = _pyramid(stiffer_nh=1e-3)
    pair = v.degenerate_sets[0]
    alone = next(m.index_1based for m in v.modes
                 if m.index_1based not in pair.modes)
    w = v.with_set_turned(pair.modes, [1.0, 2.0]).with_frequency_scale(0.96)
    for k, whose in ((alone, "the result's"),
                     (pair.modes[0], "its combination's unscaled")):
        said = w.motion(states.thermal()).with_mode(
            k, states.thermal()).set_apart_modes
        assert (f"mode {k} at {w.mode(k).frequency_cm1:g} cm⁻¹, {whose} "
                f"{w.mode(k).result_frequency_cm1:g}") in said, said


#: EACH ROW: a turn refused, and what its refusal says.
_TURNS_REFUSED = {
    "two modes of no one set": (
        lambda v, s: ((next(k for k in range(1, 7)
                            if not v.mode(k).degenerate_partners),
                       s.modes[0]), [1.0, 0.0]),
        "are not of one degenerate set"),
    "one mode": (lambda v, s: (s.modes[:1], [1.0]), "two or more modes"),
    "a mode given twice": (lambda v, s: ((s.modes[0], s.modes[0]),
                                         [1.0, 0.0]), "given twice"),
    "a number, not a list": (lambda v, s: (s.modes[0], [1.0, 0.0]),
                             "as a list"),
    "a matrix that is not orthogonal": (
        lambda v, s: (s.modes, [[1.0, 0.1], [0.0, 1.0]]),
        "orthogonal matrix"),
    "a rotation of another size": (lambda v, s: (s.modes, [1.0, 0.0, 0.0]),
                                   "orthogonal matrix"),
    "coefficients all zero": (lambda v, s: (s.modes, [0.0, 0.0]),
                              "not all zero"),
    "a coefficient no number": (lambda v, s: (s.modes, [float("nan"), 1.0]),
                                "not all zero"),
    "truth values": (lambda v, s: (s.modes, [True, False]), "not all zero"),
}


@pytest.mark.parametrize("case", list(_TURNS_REFUSED))
def test_a_turn_that_is_no_turn_of_a_set_is_refused(case):
    """`engines/vibration-record.md` § 6, `with_set_turned`, *It
    refuses*: modes not of one set, one mode, a mode twice, a number where
    a list is, a matrix not orthogonal within 1e-8 or of another size,
    coefficients all zero, not numbers, or truth values -- by name.  THE
    SILENT FAILURE: two modes of different frequency mixed, the result a
    pattern of no frequency; a truth value read as a coefficient."""
    v = _pyramid()
    ask, said = _TURNS_REFUSED[case]
    modes, rotation = ask(v, v.degenerate_sets[0])
    with pytest.raises(ValueError, match=said):
        v.with_set_turned(modes, rotation)


def test_two_calculations_are_aligned_mode_for_mode():
    """`engines/vibration-record.md` § 6, `aligned_to`: the pyramid
    with its pairs turned and a mode turned over, aligned to itself as run,
    gives every mode back, overlap 1; the pyramid with one deuterium, whose
    axis is gone, aligned to it states each mode's overlap and where it came
    from, its modes the same vibration's turned only by sign, and each of
    the reference's pairs met within the span of the modes it matched.
    THE SILENT FAILURE: two calculations' modes compared by their numbers or
    their signs, a pair compared member by member though either turn is as
    much its modes."""
    v = _pyramid(stiffer_nh=1e-3)
    pair, other = (s.modes for s in v.degenerate_sets)
    single = next(k for k in range(1, 7) if not v.mode(k).degenerate_partners)
    from dataclasses import replace
    # ANOTHER CALCULATION OF IT: one mode stated the other way, as another
    # calculation's rule may, and each pair turned as its eigensolver may.
    flipped = replace(v, modes=tuple(
        replace(m, eigenvector_canonical_per_amu12=(
            -m.eigenvector_canonical_per_amu12
            if m.index_1based == single else m.eigenvector_canonical_per_amu12))
        for m in v.modes))
    t = flipped.with_set_turned(pair, [1.0, 1.0]).with_set_turned(
        other, [1.0, -3.0])
    back = t.aligned_to(v)
    assert [row.overlap for row in back.alignment] == pytest.approx(
        [1.0] * len(v.modes), abs=1e-9)
    assert back.mode_coefficients[single - 1, single - 1] == -1.0
    for m in v.modes:
        np.testing.assert_allclose(
            back.mode(m.index_1based).eigenvector_canonical_per_amu12,
            m.eigenvector_canonical_per_amu12, atol=1e-9)
    d = v.with_masses({1: 2.01410177812})
    assert d.degenerate_sets == ()
    aligned = d.aligned_to(v)
    assert sorted(k for row in aligned.alignment for k in row.from_modes) \
        == list(range(1, 7))
    # NOTHING OF d MIXED: each mode one of its own, by its sign alone.
    C = aligned.mode_coefficients
    assert np.array_equal(np.abs(C).sum(axis=1), np.ones(6))
    assert np.array_equal(np.abs(C).sum(axis=0), np.ones(6))
    # EACH OF THE REFERENCE'S PAIRS MET WITHIN ITS SPAN: the two modes
    # matched to it lie, together, as much in it as each alone states.
    for s in v.degenerate_sets:
        rows = [aligned.alignment[k - 1] for k in s.modes]
        assert all(abs(r.overlap) <= r.overlap_with_set <= 1.0 + 1e-12
                   for r in rows)
        assert min(r.overlap_with_set for r in rows) > 0.8


#: EACH ROW: an alignment refused, and what its refusal says.
_ALIGNMENTS_REFUSED = {
    "not a vibration": (lambda v: v.modes, "aligned to another vibration"),
    "other free atoms": (
        lambda v: __import__("dataclasses").replace(
            v, free_atom_idxs=(0, 1, 2)), "the same free atoms"),
    "another count of modes": (
        lambda v: __import__("dataclasses").replace(v, modes=v.modes[:5]),
        "mode for mode"),
}


@pytest.mark.parametrize("case", list(_ALIGNMENTS_REFUSED))
def test_an_alignment_to_no_like_vibration_is_refused(case):
    """`engines/vibration-record.md` § 6, `aligned_to`, *It refuses*: a
    reference that is not a vibration, holds other free atoms or another
    count of modes -- by name.  THE SILENT FAILURE: modes matched across
    two different molecules, every overlap a number of nothing."""
    v = _pyramid()
    make, said = _ALIGNMENTS_REFUSED[case]
    with pytest.raises(ValueError, match=said):
        v.aligned_to(make(v))


def test_a_results_atom_map_and_its_sets_are_read_from_the_file(
        isolated_projects_root, tmp_path):
    """`engines/vibration.md` § 6.1, § 6.6: the carried CO2's result names
    its atoms' map through the atom index door, by the result's one version
    rule; and a copy whose degenerate sets are not its structure's -- none,
    another set, another spread -- is refused, naming what the structure's
    symmetry makes them; a set's key the reader does not know is said, not
    read (`execution/job-contracts.md` § 6.1b).  THE SILENT FAILURES: the
    atom map of a result file a traceback; a file's sets taken as stated
    where its own structure and modes say otherwise."""
    import json
    from molbuilder.postprocess import atom_index_map
    from molbuilder.spectra.results import SpectraResults
    from support.real_runs import carried
    path = (carried(isolated_projects_root, "CO2") / "01_freq" / "run-0"
            / "CO2.spectra.json")
    assert atom_index_map(path).listed_by == "user_index"
    d = json.loads(path.read_text())
    assert [x["modes"] for x in d["degenerate_sets"]] == [[1, 2]]
    for wrong, said in (([], "the structure's symmetry makes them"),
                        ([{**d["degenerate_sets"][0], "modes": [3, 4]}],
                         "the structure's symmetry makes them"),
                        ([{**d["degenerate_sets"][0], "spread_cm1": 1.0}],
                         "spread_cm1 is 1.0")):
        with pytest.raises(ValueError, match=said):
            SpectraResults.from_dict({**d, "degenerate_sets": wrong})
    with pytest.warns(UserWarning, match="spred_cm1"):
        got = SpectraResults.from_dict({**d, "degenerate_sets": [
            {**d["degenerate_sets"][0], "spred_cm1": 1.0}]})
    assert [list(x["modes"]) for x in got.degenerate_sets] == [[1, 2]]


def test_the_sweep_matches_a_turned_pair_as_one_set(isolated_projects_root):
    """`engines/vibration.md` § 5.9: the sweep's matching of two stages'
    modes is the one alignment's -- the carried CO2 against a copy with its
    bend pair turned by 0.6 rad within itself, as another stage's
    eigensolver may: every mode matched, every overlap whole.  THE SILENT
    FAILURE: a degenerate pair's turn
    between two displacement steps reported as a changed motion."""
    from dataclasses import replace
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.spectra.displacement_sweep import match_modes
    from support.real_runs import carried
    ref = parse_spectra_json(str(carried(isolated_projects_root, "CO2")
                                 / "01_freq" / "run-0" / "CO2.spectra.json"))
    a, b = (np.asarray(m.eigenvector_canonical, float) for m in ref.modes[:2])
    c, s_ = np.cos(0.6), np.sin(0.6)
    other = replace(ref, modes=[
        replace(ref.modes[0], eigenvector_canonical=c * a + s_ * b),
        replace(ref.modes[1], eigenvector_canonical=-s_ * a + c * b),
        *ref.modes[2:]])
    masses = ref.atoms_weighted(ref.free_atom_idxs)[1]
    index, overlap = match_modes(ref, other, masses)
    assert sorted(index) == [0, 1, 2, 3]
    assert overlap == pytest.approx([1.0] * 4, abs=1e-9)


def test_the_sweep_compares_a_sets_members_rank_for_rank(
        isolated_projects_root):
    """`engines/vibration.md` § 5.9: within a degenerate set the sweep's row
    of each member is the other stage's member of its rank -- lowest with
    lowest -- and its overlap the set's, one number for the set's rows.
    The carried CO2 against a stage whose bend pair a coarser mesh split by
    2 cm-1, mixed one member with a stretch by a tenth and its eigensolver
    turned by 1.2 rad, past the half turn where the shapes pair the lower
    with the higher.  THE SILENT FAILURES: the pair's change read against
    the other member, the split's widening shown as one member up and one
    down by less; each member's row given another overlap, one member's
    beside another member's frequency."""
    from dataclasses import replace
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.spectra.displacement_sweep import mode_rows
    from support.real_runs import carried
    ref = parse_spectra_json(str(carried(isolated_projects_root, "CO2")
                                 / "01_freq" / "run-0" / "CO2.spectra.json"))
    assert [list(g["modes"]) for g in ref.degenerate_sets] == [[1, 2]]
    (a, b), f = ((np.asarray(m.eigenvector_canonical, float)
                  for m in ref.modes[:2]), ref.modes[0].frequency_cm1)
    stretch = np.asarray(ref.modes[2].eigenvector_canonical, float)
    c, s_ = np.cos(1.2), np.sin(1.2)
    other = replace(ref, modes=[
        replace(ref.modes[0], eigenvector_canonical=c * a + s_ * b
                + 0.1 * stretch, frequency_cm1=f - 1.0),
        replace(ref.modes[1], eigenvector_canonical=-s_ * a + c * b,
                frequency_cm1=f + 1.0),
        *ref.modes[2:]])
    rows = mode_rows(ref, [("fine", ref), ("coarse", other)],
                     ref.atoms_weighted(ref.free_atom_idxs)[1])
    assert [r["matched_index_1based"]["coarse"] for r in rows] == [1, 2, 3, 4]
    assert [r["change_from_reference_cm1"]["coarse"] for r in rows[:2]] == \
        pytest.approx([f - 1.0 - ref.modes[0].frequency_cm1,
                       f + 1.0 - ref.modes[1].frequency_cm1], abs=1e-9)
    pair_overlap = [r["overlap"]["coarse"] for r in rows[:2]]
    assert pair_overlap[0] == pair_overlap[1] < 0.999
    assert [r["overlap"]["coarse"] for r in rows[2:]] == pytest.approx(
        [1.0] * 2, abs=1e-9)


def test_the_data_files_sets_table_holds_sets_of_any_size(
        isolated_projects_root, tmp_path):
    """`model/datafiles.md` § 9.2, `/modes/degenerate_sets`: a set of three
    and a set of two read back as written, the shorter row's padding its
    fill; a row stating a key the table does not know refused at the
    write.  The carried methanol's payload, its table given those sets.
    THE SILENT FAILURES: a pair read back with a mode -1 in it; a key a
    writer starts stating dropped from the data file."""
    import json
    from molbuilder.spectra.datafile import (SpectraDataError,
                                             read_spectra_data,
                                             write_spectra_data)
    from support.real_runs import carried
    d = json.loads((carried(isolated_projects_root, "methanol") / "01_freq"
                    / "run-0" / "methanol.spectra.json").read_text())
    sets = [{"modes": [1, 2, 3], "frequency_cm1": 800.0, "spread_cm1": 1.5},
            {"modes": [4, 5], "frequency_cm1": 1200.0, "spread_cm1": 0.5}]
    path = tmp_path / "methanol.spectra.nc"
    write_spectra_data({**d, "degenerate_sets": sets}, path,
                       json_sha256="0" * 64, label="methanol")
    assert read_spectra_data(path)["degenerate_sets"] == sets
    with pytest.raises(SpectraDataError, match="spred_cm1"):
        write_spectra_data({**d, "degenerate_sets": [{**sets[1],
                                                      "spred_cm1": 0.5}]},
                           tmp_path / "other.spectra.nc",
                           json_sha256="0" * 64, label="other")


def test_a_vibrations_result_holds_both_held_labels_and_its_data_file_says_so(
        isolated_projects_root, tmp_path):
    """`engines/vibration.md` § 2.3a and § 6.10 (*the held atoms*),
    `model/datafiles.md` (the `held` column): a vibration's result reads as
    held every atom of both held labels, and its data file marks them held
    -- the carried CO2, its carbon labelled `frozen_for_spectrum` where the
    run labelled it `frozen_atoms`.

    THE SILENT FAILURES: a result refused, or read with that atom free; a
    data file saying an atom the Hessian held was free -- a reader then
    expecting its rows in the modes."""
    import json
    from molbuilder.ncdata import read_file
    from molbuilder.spectra import datafile
    from molbuilder.spectra.datafile import write_spectra_data
    from molbuilder.spectra.results import SpectraResults
    from molbuilder.structure import Structure
    from support.real_runs import carried
    d = json.loads((carried(isolated_projects_root, "CO2") / "01_freq"
                    / "run-0" / "CO2.spectra.json").read_text())
    # THE CARBON RELABELLED through the structure's own doors.
    s = Structure.from_dict(d["structure"])
    assert s.labels() == {FROZEN_LABEL: [2]}, s.labels()
    s.set_label(FROZEN_LABEL, [])
    s.set_label(FROZEN_FOR_SPECTRUM_LABEL, [2])
    d["structure"] = s.to_dict(view=False)
    path = write_spectra_data(d, tmp_path / "CO2.spectra.nc",
                              json_sha256="0" * 64, label="CO2")
    got = read_file(path, family=datafile.FAMILY)
    assert list(got["groups"]["structure"]["variables"]["held"]["data"]) \
        == [0, 0, 1]
    assert list(SpectraResults.from_dict(d).frozen_atom_idxs) == [2]


def test_a_vibrations_optical_data_file_marks_both_held_labels_held(
        isolated_projects_root, tmp_path):
    """`model/datafiles.md` (the `held` column), `engines/vibration.md`
    § 2.3a: the optical calls' data file marks held every atom of both held
    labels, as the result's does -- the carried CO2's, its carbon labelled
    `frozen_for_spectrum` where the run labelled it `frozen_atoms`.

    THE SILENT FAILURE: the optical file saying an atom the Hessian held was
    free, its Raman read as if that atom moved."""
    import json
    from molbuilder.ncdata import read_file
    from molbuilder.spectra import optical_data
    from molbuilder.structure import Structure
    from support.real_runs import carried
    run = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0"
    payload = {**optical_data.read_optical_data(run / "CO2.optical.nc"),
               "engine": json.loads(
                   (run / "CO2.spectra.json").read_text())["engine"]}
    s = Structure.from_dict(payload["structure"])
    assert s.labels() == {FROZEN_LABEL: [2]}, s.labels()
    s.set_label(FROZEN_LABEL, [])
    s.set_label(FROZEN_FOR_SPECTRUM_LABEL, [2])
    path = optical_data.write_optical_data(
        {**payload, "structure": s.to_dict(view=False)},
        tmp_path / "CO2.optical.nc")
    got = read_file(path, family=optical_data.FAMILY)
    assert list(got["groups"]["structure"]["variables"]["held"]["data"]) \
        == [0, 0, 1]
