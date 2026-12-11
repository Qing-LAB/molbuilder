"""THE model molecule a vibration test computes with, built as the result's
reader builds a `vibration.Vibration` (`engines/vibration-frames.md` § 1).

Three atoms, three modes at 120, 700 and 1600 cm-1 orthonormal with the
masses, ``sum_A m_A L_k,A . L_l,A = delta_kl`` -- so the closed forms of
`science/vibrational-averaging.md` § 2b.5 and § 2c hold for it -- at the
record's temperature given, the structure it states beside it; with
``held``, a fourth atom held still, every mode zero on it.  Its geometry
carries digits beyond the 10^-6 Å a pair holds, as a relaxation's does, so
a set read back holds frame 0 rounded.  One builder for the mechanics'
tests and the frame sets' (`tests/test_vibration_mechanics.py`,
`tests/test_vibration_frames.py`).

WHY TYPED (`docs/process/testing.md` § 6, the user's choice of 2026-11-24):
the closed forms need modes known on paper, and the writer's and reader's
fast rows stand on the same model; a real computed vibration's road is the
end-to-end's (`tests/test_vibration_mechanics_e2e.py`).

A second molecule, :func:`model_hydroxyl`, for the bond check
(`engines/vibration-frames.md` § 4.1): a hydroxyl hydrogen free on a held
oxygen, its three modes the hydrogen's own moves along x, y and z -- a
stretch along the O-H bond and two turns across it, each known on paper.
Both are given their bonds as the result's reader gives them, by the
vibration's bond rule (`chemistry.bonds_of`).

A molecule of springs, :func:`model_springs`, for the modes at other masses
(`engines/vibration.md` § 6.11, part 6): any atoms, each spring along its bond,
its modes and the force constants a result stores from the road's own
assembly (`results.result_modes`) -- a spring's frequency at any masses
known on paper, and the Teller-Redlich product rule exact, which holds only
for a block a slide or a turn leaves unchanged, as a spring's at rest is.

And the sign rule read off the numbers, :func:`each_first_as_large_is_positive`
(`engines/vibration.md` § 4.5), which the assembly's tests and the engines'
end-to-end tests ask of every mode they read.
"""
from __future__ import annotations

import numpy as np
from molbuilder.structure import FROZEN_LABEL


def _bonded(elements, positions):
    """The bonds, as the result's reader finds them on the host
    (`SpectraResults.vibration`: `chemistry.bonds_of`)."""
    from molbuilder.chemistry import bonds_of
    return bonds_of(elements, np.asarray(positions, dtype=float))


#: THE HYDROXYL'S NUMBERS: the held carbon and oxygen and the free hydrogen
#: along x -- the O-H bond 0.9712345678 Å, beyond a pair's six decimals --
#: the hydrogen's two turns across the bond (y, z) and its stretch along it
#: (x), in cm-1.
HYDROXYL_POSITIONS = ((-1.4312345678, 0.0, 0.0), (0.0, 0.0, 0.0),
                      (0.9712345678, 0.0, 0.0))
HYDROXYL_TURNS_CM1 = (400.0, 420.0)
HYDROXYL_STRETCH_CM1 = 3700.0
M_H = 1.008


def model_hydroxyl(record_temperature_k=300.0):
    """A hydroxyl hydrogen (atom 2) free on a held oxygen (atom 1), a held
    carbon (atom 0) beyond: modes 1 and 2 the hydrogen's turns across the
    O-H bond (y, z), mode 3 its stretch along it (x), each row
    ``e / sqrt(m_H)`` -- orthonormal with the masses."""
    from molbuilder import vibration as V
    from molbuilder.structure import Structure
    elements = ("C", "O", "H")
    masses = np.array([12.011, 15.999, M_H])
    a = 1.0 / np.sqrt(M_H)
    rows = ((0.0, a, 0.0), (0.0, 0.0, a), (a, 0.0, 0.0))
    nus = (*HYDROXYL_TURNS_CM1, HYDROXYL_STRETCH_CM1)
    modes = tuple(V.Mode(index_1based=k + 1, frequency_cm1=nu, has_imag=False,
                         eigenvector_canonical_per_amu12=np.array([row]))
                  for k, (nu, row) in enumerate(zip(nus, rows)))
    xyz = "".join(f"{el} {x!r} {y!r} {z!r}\n" for el, (x, y, z)
                  in zip(elements, HYDROXYL_POSITIONS))
    return V.Vibration(
        modes=modes, free_atom_idxs=(2,), masses_amu=masses,
        element_symbols=elements,
        positions_ang=np.array(HYDROXYL_POSITIONS),
        record_temperature_k=record_temperature_k,
        structure=Structure.from_xyz(f"3\nhydroxyl\n{xyz}"),
        bonds=_bonded(elements, HYDROXYL_POSITIONS))


#: THE HYDROXYL ACROSS A CELL'S BOUNDARY: the same O-H bond, 0.9712345678 Å,
#: reached through the 10 Å cubic cell's boundary along x -- the held oxygen
#: near the cell's far face, the free hydrogen near its near one.
ACROSS_CELL_ANG = 10.0
ACROSS_POSITIONS = ((9.5123456789, 5.0, 5.0), (0.4835802467, 5.0, 5.0))


def model_hydroxyl_across(axis_kinds, record_temperature_k=300.0):
    """The hydroxyl's hydrogen (atom 1) free on a held oxygen (atom 0) whose
    bond crosses a 10 Å cubic cell's boundary along x, the cell's axes of
    ``axis_kinds`` -- its bonds as the result's reader finds them, by the
    nearest image along every axis that is not isolated
    (`chemistry.bonds_of`); modes 1 and 2 the hydrogen's turns across the
    bond (y, z), mode 3 its stretch along it (x)."""
    from molbuilder import vibration as V
    from molbuilder.chemistry import bonds_of
    elements = ("O", "H")
    a = 1.0 / np.sqrt(M_H)
    rows = ((0.0, a, 0.0), (0.0, 0.0, a), (a, 0.0, 0.0))
    nus = (*HYDROXYL_TURNS_CM1, HYDROXYL_STRETCH_CM1)
    modes = tuple(V.Mode(index_1based=k + 1, frequency_cm1=nu, has_imag=False,
                         eigenvector_canonical_per_amu12=np.array([row]))
                  for k, (nu, row) in enumerate(zip(nus, rows)))
    return V.Vibration(
        modes=modes, free_atom_idxs=(1,), masses_amu=np.array([15.999, M_H]),
        element_symbols=elements, positions_ang=np.array(ACROSS_POSITIONS),
        record_temperature_k=record_temperature_k,
        bonds=bonds_of(elements, np.array(ACROSS_POSITIONS),
                       cell=np.eye(3) * ACROSS_CELL_ANG,
                       axis_kinds=tuple(axis_kinds)))


def model_vibration(record_temperature_k=300.0, *, held: bool = False):
    from molbuilder import vibration as V
    from molbuilder.structure import Structure
    masses = np.array([12.0, 1.008, 15.999])
    u, _ = np.linalg.qr(np.random.default_rng(20261123).standard_normal(
        (9, 3)))
    rows = u.T.reshape(3, 3, 3) / np.sqrt(masses)[None, :, None]
    positions = [[0.0, 0.0, 0.0], [1.0912345678, 0.0, 0.0],
                 [0.0, 1.2034567891, 0.0]]
    xyz = "".join(f"{el} {x!r} {y!r} {z!r}\n" for el, (x, y, z)
                  in zip("CHO", positions))
    elements = ["C", "H", "O"]
    if held:
        masses = np.append(masses, 1.008)
        xyz += "H 3 3 3\n"
        positions.append([3.0, 3.0, 3.0])
        elements.append("H")
    modes = tuple(V.Mode(index_1based=k + 1, frequency_cm1=nu,
                         has_imag=False,
                         eigenvector_canonical_per_amu12=rows[k])
                  for k, nu in enumerate((120.0, 700.0, 1600.0)))
    n = len(positions)
    return V.Vibration(
        modes=modes, free_atom_idxs=(0, 1, 2), masses_amu=masses,
        element_symbols=tuple(elements), positions_ang=np.array(positions),
        record_temperature_k=record_temperature_k,
        structure=Structure.from_xyz(f"{n}\nmodel\n{xyz}"),
        bonds=_bonded(elements, positions))


def model_springs(positions, springs, masses, held=(), elements=None,
                  record_temperature_k=300.0):
    """A molecule of springs at rest -- each ``(a, b, k in N/m)`` along its
    bond, so its Hessian is exactly unchanged by a slide or a turn --
    through the road's own assembly of a result's modes
    (`results.result_modes`, `engines/vibration.md` § 4.5: the one harmonic
    path and the steps after it), built as the result's reader builds a
    `vibration.Vibration` (`SpectraResults.vibration`): its modes, the
    force constants a result stores, the axes it was computed on (a
    cluster's), its structure with the held atoms as `frozen_atoms` and its
    bonds.  For the modes at other masses (`engines/vibration.md` § 6.11,
    part 6): a spring's frequency at any masses is known on paper,
    ``sqrt(k / mu) / 2 pi c``."""
    from scipy import constants as codata
    from molbuilder import vibration as V
    from molbuilder.spectra.results import result_modes
    from molbuilder.structure import Structure
    bohr_m = codata.physical_constants["Bohr radius"][0]
    hartree_j = codata.physical_constants["Hartree energy"][0]
    positions = np.asarray(positions, dtype=float)
    n = len(positions)
    elements = tuple(elements or ("H",) * n)
    hessian = np.zeros((n, n, 3, 3))
    for a, b, k_si in springs:
        e = positions[b] - positions[a]
        e = e / np.linalg.norm(e)
        block = k_si * bohr_m ** 2 / hartree_j * np.outer(e, e)
        hessian[a, a] += block
        hessian[b, b] += block
        hessian[a, b] -= block
        hessian[b, a] -= block
    held = sorted(int(i) for i in held)
    stated = result_modes(hessian, masses, positions, held,
                          ("isolated",) * 3, species=elements)
    # THE STRUCTURE AS A LABELLED ONE IS BUILT: each atom under the label
    # the engine is handed (`model/chemistry.md` § 3).
    structure = Structure(elements=list(elements), positions=positions,
                          title="springs")
    if held:
        structure.set_label(FROZEN_LABEL, held)
    return V.Vibration(
        modes=tuple(V.Mode(index_1based=int(m.index_1based),
                           frequency_cm1=float(m.frequency_cm1),
                           has_imag=bool(m.has_imag),
                           eigenvector_canonical_per_amu12=np.asarray(
                               m.eigenvector_canonical, dtype=float))
                    for m in stated.modes),
        free_atom_idxs=tuple(stated.free_atom_idxs),
        masses_amu=np.asarray(masses, float),
        element_symbols=elements, positions_ang=positions,
        species_labels=elements,
        record_temperature_k=record_temperature_k, structure=structure,
        bonds=_bonded(elements, positions),
        hessian_eh_per_bohr2=stated.hessian_eh_per_bohr2,
        engine_axis_kinds=("isolated",) * 3,
        diagonalised_sets=V.DegenerateSet.of_rows(stated.degenerate_sets))


#: A PYRAMID OF SPRINGS -- a nitrogen and three hydrogens about a threefold
#: axis, the N-H springs stiff and the H-H ones soft: six springs on four
#: atoms, rigid, so six modes, two of them pairs by its axis
#: (`engines/vibration.md` § 4.5).  ``stiffer_nh`` makes the first N-H
#: spring stiffer, as a mesh breaks an axis; ``moved_ang`` moves the first
#: hydrogen along x, as a relaxation leaves an atom off; ``elements`` the
#: labels the engine is handed, each atom's species.
def springs_pyramid(stiffer_nh=0.0, masses=(14.007, 1.008, 1.008, 1.008),
                    moved_ang=0.0, elements=("N", "H", "H", "H")):
    t = np.radians(68.0)
    r = [[0.0, 0.0, 0.0]] + [[np.sin(t) * np.cos(2 * np.pi * k / 3),
                              np.sin(t) * np.sin(2 * np.pi * k / 3),
                              -np.cos(t)] for k in range(3)]
    r = np.asarray(r) * 1.012
    r[1, 0] += moved_ang
    return model_springs(
        r, [(0, 1, 600.0 * (1.0 + stiffer_nh)), (0, 2, 600.0),
            (0, 3, 600.0), (1, 2, 50.0), (1, 3, 50.0), (2, 3, 50.0)],
        np.asarray(masses, dtype=float), elements=elements)


#: THE DEUTERIUM ATOM'S MASS, amu (NIST, *Atomic Weights and Isotopic
#: Compositions*, read 2026-11-28): the person's number, as `with_masses`
#: takes it -- molbuilder keeps no table of isotopes
#: (`engines/vibration.md` § 6.11, part 6).
M_D = 2.01410177812

#: A WATER OF SPRINGS' NUMBERS (:func:`springs_water`): the oxygen at the
#: origin, its hydrogens at the road's water's 0.9578 Å and 104.5°, two
#: O-H springs and a weak H-H one (N/m), the standard atomic weights.
SPRINGS_WATER_POSITIONS = ((0.0, 0.0, 0.0), (0.7572, 0.5865, 0.0),
                           (-0.7572, 0.5865, 0.0))
SPRINGS_WATER_SPRINGS = ((0, 1, 800.0), (0, 2, 800.0), (1, 2, 70.0))
SPRINGS_WATER_MASSES = (15.999, M_H, M_H)


def springs_water():
    """THE one water of springs (:func:`model_springs`), every atom by its
    element, as the result's reader builds one: its three modes through
    the road's diagonalisation, its force constants a slide or a turn leaves
    unchanged -- what the modes at other masses' tests ask of a free
    molecule (the Teller-Redlich product rule exact on it)."""
    return model_springs(SPRINGS_WATER_POSITIONS, SPRINGS_WATER_SPRINGS,
                         SPRINGS_WATER_MASSES, elements=("O", "H", "H"))


def each_first_as_large_is_positive(modes) -> bool:
    """`engines/vibration.md` § 4.5's rule, read off the numbers: in each
    mode -- its free atoms' rows in the user order, x, y, z -- the first
    component whose size is within 1 % of the largest is positive."""
    for mode in modes:
        flat = np.asarray(mode, dtype=float).reshape(-1)
        size = np.abs(flat)
        first = next(i for i, s in enumerate(size) if s >= 0.99 * size.max())
        if flat[first] <= 0.0:
            return False
    return True
