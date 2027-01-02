"""The whole-body motions a vibration must remove, and the one path that removes them.

The science is ``docs/science/normal-modes.md``: § 3.1 is the rank rule
computed here, § 3.1a says which whole-body motions a lattice permits, § 6
R1-R4 are the rules these two functions hold, and § 7 is the test they are
checked by.  This module is the ONE derivation of ``n_rigid`` (R1): no
caller tabulates the count, branches on how many atoms are held, or asks
whether a molecule is straight.  Those answers fall out of a rank -- why a
rank and never a table of cases is § 3.

THE THERMOCHEMISTRY's sums live here too (`engines/vibration.md` § 4.7):
the harmonic vibrational sums, the grid's one assembly both regimes write
(:func:`thermo_grid`), the block both routes state (:func:`thermo_block`,
:func:`vibrational_only_thermo`) and the one caveat on its entropy
(:data:`LOW_MODES_CAVEAT`).

TRAVELS AS ITSELF, in both bundles: the PySCF vibration script imports it
from ``mb_pyscf.pyz`` and runs the projection inside its run
(`runwrap.members`, `engines/pyscf.md` § 3), and a SIESTA
vibration's `fc` record step runs it from ``mb_vibration.pyz``
(`runwrap.members`, `engines/vibration-siesta-run.md` § 3) -- both where this
package is not installed, so it imports only the ``constants``, the
oscillator's mechanics (`oscillator`), the free atoms' rule
(`atom_permutation.free_atoms`) and the units table's spelling of a unit
(`units`, the caveat's wavenumber) that travel beside it.

THE FORCE CONSTANTS' LAYOUT lives here too, both ways: the free-free block
a result states (:func:`free_block`, `engines/vibration.md` § 6.2), the
full table this path takes from it again (:func:`over_atoms`) and the path
run on a stored block (:func:`modes_of_block`) -- which the reader's check
of a result's modes and `Vibration.with_masses` ask -- with each stored
frequency's eigenvalue (:func:`eigenvalues_of`).

EACH MODE'S SIGN is fixed here, by one rule (:func:`signs_fixed`,
`engines/vibration.md` § 4.5), which the one assembly of a result's modes
(`spectra.results.result_modes`) and :func:`modes_of_block` apply in the
user order.

THE MODES OF ONE FREQUENCY are read here from the structure's symmetry
(:func:`symmetry_operations`, :func:`degenerate_sets`, the table a result
states them in, :func:`degenerate_set_rows`; `engines/vibration.md` § 4.5),
which the one assembly, the reader's check (`spectra.derived`) and
`Vibration.with_masses` ask; and two calculations' modes are aligned one by
one (:func:`aligned_modes`, `engines/vibration-record.md` § 6), which
`Vibration.aligned_to` and the displacement sweep ask -- on the host alone, its
scipy imported there.

THE MODES' TEMPERATURES live here too, beside the thermochemistry's grid
they extend (:func:`mode_temperatures`, `engines/vibration.md` § 6.6,
`engines/vibration-record.md` § 3): the list a result states each mode's spread
and mean quanta at, asked by the derived values' writer and reader
(`spectra.derived`) and by a result's modes (`spectra.results`).

THE FREE ATOMS this path's block and motions are taken over are the order
record's module's (`atom_permutation.free_atoms`, `engines/vibration.md`
§ 4.5): every atom not held, ascending -- the held-first order's tail.
"""
from __future__ import annotations

# TWO WAYS, because this module travels (above).
try:                                        # inside molbuilder
    from ..constants import (BOLTZMANN_HARTREE_K, CM1_KELVIN,
                             CM1_PER_SQRT_HARTREE_BOHR2_AMU, HARTREE_CM1)
    from ..oscillator import bose_einstein_mean_quanta
    from ..atom_permutation import free_atoms
    from ..units import UNIT_ON_A_PAGE
except ImportError:                         # beside a job, in either bundle
    from constants import (BOLTZMANN_HARTREE_K, CM1_KELVIN,
                           CM1_PER_SQRT_HARTREE_BOHR2_AMU, HARTREE_CM1)
    from oscillator import (  # type: ignore[no-redef]
        bose_einstein_mean_quanta)
    from atom_permutation import free_atoms  # type: ignore[no-redef]
    from units import UNIT_ON_A_PAGE  # type: ignore[no-redef]


def rigid_motions(positions, held, axis_kind, cell=None, tol_ang=1e-3):
    """The whole-body motions that survive holding ``held`` still, over the free atoms.

    ``positions`` are every atom's coordinates, shape (n_atoms, 3), in
    Angstrom.  ``held`` is the set of 0-based atom indices held in place
    (may be empty).  ``axis_kind`` is the per-axis kind the ENGINE computes
    on (``cell.engine_axis_kinds``: the structure's in a cell, a cluster's
    in free space) -- three of ``"periodic"``, ``"isolated"``,
    ``"transport"`` -- and
    ``cell`` its lattice vectors as ROWS, required whenever an axis is
    not isolated: which turns survive depends on the vectors, not only on
    how many there are.

    Returns an array of shape (n_rigid, n_free, 3), its rows the free atoms
    in `atom_permutation.free_atoms`' order: an orthonormal basis
    (plain Euclidean, over the free atoms' Cartesian coordinates) of the
    motions that cost this system no energy and leave every held atom
    exactly where it is.  Its length is ``n_rigid(F)`` of
    science/normal-modes.md § 3.1.

    The rule, with no cases:

    1. The energy is invariant under three translations, and under the
       rotations whose generator maps every lattice vector onto itself --
       an antisymmetric ``A`` with ``A.a = 0`` for every lattice vector
       ``a`` of a non-isolated axis.  With the axial vector ``w`` of ``A``
       that reads ``w x a = 0``, so ``w`` lies in the null space of the
       stacked cross-product matrices of those vectors: three such ``w``
       with no lattice, one for a wire, none for a slab or a crystal.
       An axis that continues (``"transport"``) binds a turn exactly as a
       repeating one does.
    2. Of the combinations of those motions, keep the ones that move no
       held atom: the null space of the held atoms' rows.
    3. Of what survives, keep what actually moves a free atom: the rank of
       the free atoms' rows restricted to the survivors.  A straight
       molecule's turn about its own axis, a lone atom's turns, and CO2's
       turn about a held O...O line with the carbon on it all vanish here,
       unasked.

    ``tol_ang`` decides steps 2 and 3, in Angstrom per unit motion: a
    combination whose root-sum-square displacement of the atoms in
    question is below it moves nothing the geometry can resolve.  A
    millionth of an Angstrom would make a molecule bent by numerical noise
    "not straight" and hand a real bend to the projection; a tenth would
    call a genuinely bent molecule straight.  PySCF's own linearity test
    sits at a moment of inertia of 5e-6 amu.A^2, which for a light atom is
    this order of off-axis distance.
    """
    import numpy as _np

    R = _np.asarray(positions, dtype=float).reshape(-1, 3)
    n = R.shape[0]
    held_idx = sorted({int(i) for i in held})
    free_idx = free_atoms(n, held_idx)
    kinds = tuple(str(k) for k in axis_kind)
    if len(kinds) != 3:
        raise ValueError(f"axis_kind must name three axes; got {kinds!r}")

    def _nullspace(M, tol):
        # The columns spanning {x : M x = 0}, to the given tolerance on
        # the singular values.
        # Vt WHOLE only where M has fewer rows than columns (its null
        # space then needs Vt's every row); with as many rows or more, Vt
        # is already the whole m x m matrix -- and U, never read, is not
        # built at (3 n_held)^2.
        M = _np.asarray(M, dtype=float)
        _, s, vt = _np.linalg.svd(M, full_matrices=M.shape[0] < M.shape[1])
        rank = int((s > tol).sum())
        return vt[rank:].T

    # 1. The motions the energy is invariant under.
    lattice_axes = [i for i, k in enumerate(kinds) if k != "isolated"]
    if lattice_axes:
        if cell is None:
            raise ValueError(
                f"axis_kind {kinds!r} has a non-isolated axis, so the "
                f"lattice vectors are needed to say which turns survive; "
                f"pass cell=")
        C = _np.asarray(cell, dtype=float).reshape(3, 3)
        cross = []
        for i in lattice_axes:
            a = C[i]
            cross.append(_np.array([[0.0, -a[2], a[1]],
                                    [a[2], 0.0, -a[0]],
                                    [-a[1], a[0], 0.0]]))
        M = _np.vstack(cross)
        w_basis = _nullspace(M, 1e-8 * max(1.0, float(_np.abs(M).max())))
    else:
        w_basis = _np.eye(3)
    centre = R.mean(axis=0)
    columns = [_np.tile(e, (n, 1)) for e in _np.eye(3)]
    columns += [_np.cross(w, R - centre) for w in w_basis.T]
    G = _np.stack([c.reshape(-1) for c in columns], axis=1)   # (3n, m)
    G3 = G.reshape(n, 3, G.shape[1])

    # 2. Keep the combinations that leave every held atom in place.
    if held_idx:
        N = _nullspace(G3[held_idx].reshape(-1, G.shape[1]), tol_ang)
    else:
        N = _np.eye(G.shape[1])
    if N.shape[1] == 0 or not free_idx:
        return _np.zeros((0, len(free_idx), 3))

    # 3. Keep what actually moves a free atom.
    S = G3[free_idx].reshape(-1, G.shape[1]) @ N               # (3 n_free, k)
    U, s, _ = _np.linalg.svd(S, full_matrices=False)
    keep = int((s > tol_ang).sum())
    return U[:, :keep].T.reshape(keep, len(free_idx), 3)


def mode_count(positions, held, axis_kind, cell=None):
    """``(n_free, n_rigid, n_modes)`` -- how many atoms are free, how many
    whole-body motions survive holding ``held`` (:func:`rigid_motions`, R1)
    and how many modes a run reports: ``3 * n_free - n_rigid`` (R2), the
    count :func:`vibrational_modes` returns by construction -- asked by every
    count said before or beside a run (prep's checks, its size line, the
    Methods text).  ``positions``, ``held``, ``axis_kind`` and ``cell`` as
    :func:`rigid_motions` takes them."""
    n_free = len(free_atoms(len(positions), sorted({int(i) for i in held})))
    n_rigid = len(rigid_motions(positions, held, axis_kind, cell=cell))
    return n_free, n_rigid, 3 * n_free - n_rigid


def vibrational_modes(hessian, masses, positions, held, axis_kind, cell=None):
    """Every vibration of the system, and nothing that is not one (R2-R4).

    ``hessian`` is the FULL second-derivative table over all atoms, shape
    (n_atoms, n_atoms, 3, 3), in any energy/length^2 unit; ``masses`` one
    per atom, in any mass unit; the rest as for ``rigid_motions``.

    Returns ``(eigenvalues, modes, patterns)``:

    * ``eigenvalues`` -- shape (n_vib,), ascending, in hessian units per
      mass unit; a negative one is an imaginary mode.  ``n_vib`` is
      exactly ``3 * n_free - n_rigid`` (R2), by construction: the
      mass-weighted Hessian is diagonalised in the complement of the
      removed motions, so nothing removed can come back as a mode.
    * ``modes`` -- shape (n_vib, n_free, 3), Cartesian, its rows the free
      atoms in `atom_permutation.free_atoms`' order, in the canonical
      mass-weighted normalisation ``sum_k m_k |L_k|^2 = 1`` with the
      masses as given.
    * ``patterns`` -- what was removed, from ``rigid_motions``, shape
      (n_rigid, n_free, 3), so the report can say what it was (R7).

    The held atoms enter in two places only: which block of the Hessian
    is kept -- the free-free block of the TRUE Hessian, with the held
    atoms present in the energy (normal-modes.md § 3) -- and which motions
    survive holding them.  With nothing held this is the free-molecule
    calculation; there is no second path (R3).
    """
    import numpy as _np

    H = _np.asarray(hessian, dtype=float)
    m = _np.asarray(masses, dtype=float).reshape(-1)
    n = m.shape[0]
    if H.shape != (n, n, 3, 3):
        raise ValueError(
            f"hessian must have shape (n_atoms, n_atoms, 3, 3) = "
            f"({n}, {n}, 3, 3) for {n} masses; got {H.shape}")
    if (m <= 0).any():
        raise ValueError("every mass must be positive")
    held_idx = sorted({int(i) for i in held})
    free_idx = free_atoms(n, held_idx)
    nf = len(free_idx)
    patterns = rigid_motions(positions, held_idx, axis_kind, cell)

    # The free-free block, mass-weighted: H_ij / sqrt(m_i m_j) per 3x3.
    h2 = free_block(H, free_idx).reshape(3 * nf, 3 * nf)
    sqm = _np.sqrt(m[free_idx])
    wgt = _np.repeat(1.0 / sqm, 3)
    hmw = h2 * _np.outer(wgt, wgt)
    hmw = 0.5 * (hmw + hmw.T)

    # The complement of the removed motions, in the mass-weighted metric:
    # a Cartesian motion u is the mass-weighted vector sqrt(m) u.
    n_rigid = patterns.shape[0]
    if n_rigid:
        V = (patterns * sqm[None, :, None]).reshape(n_rigid, -1).T
        U, _, _ = _np.linalg.svd(V, full_matrices=True)
        B = U[:, n_rigid:]
    else:
        B = _np.eye(3 * nf)
    hred = B.T @ hmw @ B
    hred = 0.5 * (hred + hred.T)
    lam, modes_red = _np.linalg.eigh(hred)
    L_mw = B @ modes_red                                        # (3nf, n_vib)
    L_cart = L_mw.T.reshape(-1, nf, 3) / sqm[None, :, None]
    return lam, L_cart, patterns


def free_block(hessian, free_rows):
    """THE FORCE CONSTANTS AS A RESULT STATES THEM (`engines/vibration.md`
    § 6.2): the free-free block of ``hessian`` -- the full table this path
    takes, ``(n_atoms, n_atoms, 3, 3)`` -- over the atoms ``free_rows``, in
    that order, laid out ``(n_free, 3, n_free, 3)``: free atom ``a``, its
    axis, free atom ``b``, its axis, so it reshapes to the
    ``3 n_free x 3 n_free`` matrix.  ``free_rows`` are the block's own
    indices of the free atoms in the order the result lists them (the user
    order: a sorted copy's rows put back, § 5.2).  As handed to this path:
    neither symmetrised nor converted here."""
    import numpy as _np
    H = _np.asarray(hessian, dtype=float)
    rows = [int(i) for i in free_rows]
    return H[_np.ix_(rows, rows)].transpose(0, 2, 1, 3)


def over_atoms(block, free_idxs, n_atoms):
    """THE FULL TABLE THIS PATH TAKES from a result's force constants
    (:func:`free_block`'s layout, ``(n_free, 3, n_free, 3)``): ``(n_atoms,
    n_atoms, 3, 3)``, the block at the free atoms ``free_idxs`` and every
    held atom's rows zero -- never read by :func:`vibrational_modes`, which
    takes the free-free block -- so a result's modes are diagonalised again
    by the one path (`engines/vibration.md` § 4.5)."""
    import numpy as _np
    B = _np.asarray(block, dtype=float)
    free = [int(i) for i in free_idxs]
    n_free = len(free)
    if B.shape != (n_free, 3, n_free, 3):
        raise ValueError(
            f"the force constants are ({n_free}, 3, {n_free}, 3) over the "
            f"{n_free} free atoms; got {B.shape}")
    H = _np.zeros((int(n_atoms), int(n_atoms), 3, 3))
    H[_np.ix_(free, free)] = B.transpose(0, 2, 1, 3)
    return H


def modes_of_block(block, free_idxs, masses, positions, axis_kind,
                   cell=None):
    """THE ONE HARMONIC PATH ON A STORED BLOCK (`engines/vibration.md`
    § 4.5): a result's force constants ``block`` (:func:`free_block`'s
    layout) at the free atoms ``free_idxs``, every other atom of ``masses``
    held -- :func:`over_atoms`' table handed to :func:`vibrational_modes`
    at ``masses``, ``positions``, ``axis_kind`` and ``cell``, its answer
    returned with each mode's sign by § 4.5's rule
    (:func:`signs_fixed`).  Asked by the reader's check of a result's
    modes at the result's masses (`spectra.derived`, § 6.6) and by
    `Vibration.with_masses` at others (`engines/vibration-record.md` § 6)."""
    n_atoms = len(masses)
    free = [int(i) for i in free_idxs]
    held = sorted(set(range(n_atoms)) - set(free))
    eigenvalues, modes, patterns = vibrational_modes(
        over_atoms(block, free, n_atoms), masses, positions, held, axis_kind,
        cell=cell)
    # THE ROWS ARE THE FREE ATOMS ASCENDING, the user order a result states
    # them in: each mode's sign by § 4.5's rule (:func:`signs_fixed`).
    return eigenvalues, signs_fixed(modes), patterns


def signed_omega(eigenvalues):
    """``sign(lambda) * sqrt(|lambda|)`` per mode, in atomic units: a
    negative eigenvalue of the mass-weighted Hessian is an imaginary mode,
    carried as a negative number.  The eigenvalues are
    :func:`vibrational_modes`' own, in Eh/(Bohr^2 amu)."""
    import numpy as _np
    lam = _np.asarray(eigenvalues, dtype=float)
    return _np.sign(lam) * _np.sqrt(_np.abs(lam))


def frequencies_cm1(eigenvalues):
    """Each mode's wavenumber, cm-1 -- :func:`signed_omega` through the one
    constant (``constants.CM1_PER_SQRT_HARTREE_BOHR2_AMU``), an imaginary
    mode negative.  Both routes report their modes through it."""
    return signed_omega(eigenvalues) * CM1_PER_SQRT_HARTREE_BOHR2_AMU


def eigenvalues_of(freqs_cm1):
    """:func:`frequencies_cm1`'s inverse -- each wavenumber's eigenvalue of
    the mass-weighted Hessian, ``sign(nu) (nu / c)^2`` in Eh/(Bohr^2 amu), c
    the one constant: what a result's stored frequencies are compared with
    the force constants by (`engines/vibration.md` § 6.6)."""
    import numpy as _np
    nu = _np.asarray(freqs_cm1, dtype=float) / CM1_PER_SQRT_HARTREE_BOHR2_AMU
    return _np.sign(nu) * nu * nu


def display_form(canonical):
    """Each mode rescaled so its largest absolute Cartesian component is 1
    -- the form the viewer animates alone; never for a physical amplitude,
    which the canonical form carries (the probe's nodes too,
    `engines/vibration.md` § 4.8).  A mode of zeros stays zeros.
    ``canonical`` is the modes' array, one mode per row."""
    import numpy as _np
    L = _np.asarray(canonical, dtype=float)
    out = _np.zeros_like(L)
    for k in range(L.shape[0]):
        peak = float(_np.max(_np.abs(L[k]))) if L[k].size else 0.0
        if peak > 0:
            out[k] = L[k] / peak
    return out


#: THE SIGN RULE'S "AS LARGE" (`engines/vibration.md` § 4.5): a mode's
#: components within this share of its largest count as equally large, the
#: first of them in the user order made positive.  1 %, because the
#: components a symmetry makes equal differ by up to 4e-3 of the largest in
#: the carried runs (the CO2's two oxygens at SIESTA's mesh; the methanol's
#: mirrored hydrogens by 4e-5) and a re-make moves one by about 1e-8: the
#: person's atom order decides between them, never the numerical noise.
SIGN_TIE_RTOL = 1e-2


def signs_fixed(modes):
    """EACH MODE'S SIGN, ONE RULE (`engines/vibration.md` § 4.5).
    ``modes`` holds one mode per row, each mode's free atoms in the user
    order, x, y, z per atom.  An eigenvector is fixed only up to its sign;
    each mode here is turned, where it must be, so that the first of its
    components whose size is within :data:`SIGN_TIE_RTOL` of its largest
    is positive -- so a re-make states every mode in the same direction.  A
    mode of zeros stays zeros.  A new array of ``modes``' shape."""
    import numpy as _np
    # A FRESH ROW-ORDERED COPY, so each row below is a view of it and its
    # turn lands in the answer, whatever layout ``modes`` came in.
    L = _np.array(modes, dtype=float, order="C")
    rows = L.reshape(L.shape[0], int(_np.prod(L.shape[1:], dtype=int)))
    for row in rows:
        size = _np.abs(row)
        largest = float(size.max()) if size.size else 0.0
        if largest > 0.0:
            first = int(_np.argmax(size >= largest * (1.0 - SIGN_TIE_RTOL)))
            if row[first] < 0.0:
                row *= -1.0
    return L


#: HOW NEAR AN ATOM MUST LIE TO ITS IMAGE for an operation to be the
#: structure's (`engines/vibration.md` § 4.5): far above a relaxation's
#: leftover -- the relaxed structures measured lie within 2e-4 A of their
#: images on SIESTA's mesh and 1e-6 A on PySCF -- and far below a bond.
SYMMETRY_TOL_ANG = 1e-2
#: HOW MUCH AN OPERATION MUST MIX TWO MODES to make them one set (§ 4.5):
#: within a set of d modes some operation mixes any part with the rest by
#: at least 1/sqrt(d) (Schur's orthogonality) -- 0.45 for five, the largest
#: set a point group has; a repeating cell's larger sets joined through the
#: members each operation mixes more, measured on spring crystals -- across
#: sets nothing but the run's noise, measured at most 0.054 (SIESTA's ethane
#: at 300 Ry).
SET_MIXING = 0.2


def _repeating(axis_kind, cell):
    """The cell (vectors as rows) and the axes of it that repeat, or
    ``(None, [])`` where every axis is isolated."""
    import numpy as _np
    kinds = tuple(str(k) for k in axis_kind)
    repeating = [i for i, k in enumerate(kinds) if k != "isolated"]
    if not repeating:
        return None, []
    if cell is None:
        raise ValueError(f"axis_kind {kinds!r} has an axis that repeats, so "
                         f"the structure's operations need its cell: pass "
                         f"cell=")
    return _np.asarray(cell, dtype=float).reshape(3, 3), repeating


def symmetry_operations(positions, masses, held, axis_kind, cell=None,
                        tol_ang=SYMMETRY_TOL_ANG, *, species):
    """THE STRUCTURE'S OPERATIONS (`engines/vibration.md` § 4.5): every
    rotation or reflection ``R``, with the translation it takes, that puts
    each atom on an atom of the same species and mass, held on held, every
    atom within ``tol_ang`` of its image -- ``species`` each atom's label as
    the engine is handed it, since two labels of one element (``Au1``,
    ``Au2``) may carry different basis sets or pseudopotentials
    (`model/chemistry.md` § 3) -- by the nearest image along an axis that
    repeats, whose lattice ``R`` must map onto itself: each repeating cell
    vector within ``tol_ang`` of a whole-number combination of them.
    Returns ``[(R, atom_map)]``, the identity among them, ``atom_map[i]``
    the atom ``R`` puts atom ``i`` on.

    Each candidate is fixed by where it puts one atom and the vectors to its
    two nearest neighbours not in line (their periodic images among them):
    the reference an atom of the free atoms' rarest kind, each atom of that
    kind and each pair of its neighbours at the same distances (within twice
    ``tol_ang``, and as far apart within four times it) giving ``R``
    in either handedness and the translation that takes the one atom to the
    other.  Where every atom then lies within five times ``tol_ang`` of an
    image, ``R`` is fitted again to all of them (the orthogonal Procrustes
    fit of its handedness), and kept where every atom lies within
    ``tol_ang`` of its image under the fitted operation -- so a
    relaxation's leftover in two atoms is not carried, magnified, onto the
    far ones.  No centre is assumed: a molecule written across a cell face,
    or a free layer that repeats, has its operations whatever the cell's
    wrap.  A structure whose atoms all lie on one line, a line no repeating
    axis leaves, is a linear one, and its finite operations that act on the
    bends -- the quarter turns about the line, the mirrors through and
    across it and the inversion -- about the free atoms' centre of mass
    are the ones tried, each as built -- on one line a fit cannot fix a
    turn about the line.  Its own nearest image here, not `cell`'s rule:
    this module travels beside a job, and the two agree within
    ``tol_ang``."""
    import itertools
    import numpy as _np
    r = _np.asarray(positions, dtype=float).reshape(-1, 3)
    m = _np.asarray(masses, dtype=float).reshape(-1)
    n = len(r)
    if len(species) != n:
        raise ValueError(f"symmetry_operations: {len(species)} species "
                         f"labels for {n} atoms")
    held_set = {int(i) for i in held}
    free = free_atoms(n, sorted(held_set))
    if not free:
        return []
    C, repeating = _repeating(axis_kind, cell)
    C_inv = None if C is None else _np.linalg.inv(C)
    lattice = None if C is None else C[repeating]

    def reduced(d):
        # THE NEAREST IMAGE along the axes that repeat.
        if C is None:
            return d
        frac = d @ C_inv
        for axis in repeating:
            d = d - _np.round(frac[..., axis])[..., None] * C[axis]
        return d

    kind = [(str(species[i]), round(float(m[i]), 9), i in held_set)
            for i in range(n)]
    kinds = _np.array([hash(k) for k in kind])
    found = []
    seen = set()

    def keeps_the_lattice(R):
        # EACH REPEATING CELL VECTOR within tol of a whole-number
        # combination of them.
        if lattice is None:
            return True
        moved = lattice @ R.T
        coef, *_ = _np.linalg.lstsq(lattice.T, moved.T, rcond=None)
        whole = _np.round(coef).T @ lattice
        return _np.linalg.norm(whole - moved, axis=1).max() <= tol_ang

    def matched(R, t, tol):
        # EACH ATOM'S IMAGE: the atom of its kind nearest R x + t -- a few
        # atoms tried first, so a candidate that is no operation costs few.
        few = r[:min(n, 8)] @ R.T + t
        near = _np.linalg.norm(reduced(r[None, :, :] - few[:, None, :]),
                               axis=2)
        near[kinds[:min(n, 8), None] != kinds[None, :]] = _np.inf
        if (near.min(axis=1) > tol).any():
            return None, None
        moved = r @ R.T + t
        d = _np.linalg.norm(reduced(r[None, :, :] - moved[:, None, :]),
                            axis=2)
        d[kinds[:, None] != kinds[None, :]] = _np.inf
        mapped = d.argmin(axis=1)
        if (d[_np.arange(n), mapped] > tol).any() \
                or len(set(mapped.tolist())) != n:
            return None, None
        return mapped, moved + reduced(r[mapped] - moved)

    def fitted(R, t):
        # THE OPERATION FITTED AGAIN TO EVERY ATOM'S IMAGE -- and to the
        # repeating cell vectors' whole-number images, which pin a turn the
        # atoms alone may not (atoms on one line in a box, two in a cell)
        # -- its handedness kept, and judged at tol.
        mapped, target = matched(R, t, 5.0 * tol_ang)
        if mapped is None:
            return None
        p0, q0 = r.mean(axis=0), target.mean(axis=0)
        X, Y = r - p0, target - q0
        if lattice is not None:
            coef, *_ = _np.linalg.lstsq(lattice.T, (lattice @ R.T).T,
                                        rcond=None)
            X = _np.vstack([X, lattice])
            Y = _np.vstack([Y, _np.round(coef).T @ lattice])
        U, _, Vt = _np.linalg.svd(X.T @ Y)
        flip = _np.diag([1.0, 1.0, _np.sign(_np.linalg.det(R))
                         * _np.sign(_np.linalg.det(Vt.T @ U.T))])
        R2 = Vt.T @ flip @ U.T
        if not keeps_the_lattice(R2):
            return None
        mapped, _ = matched(R2, q0 - R2 @ p0, tol_ang)
        return None if mapped is None else (R2, [int(j) for j in mapped])

    def tried(R, t, refit=True):
        if refit:
            got = fitted(R, t)
        else:
            # ON ONE LINE a fit cannot fix a turn about the line: the
            # linear structure's operations are judged as built.
            mapped, _ = matched(R, t, tol_ang)
            got = (None if mapped is None or not keeps_the_lattice(R)
                   else (R, [int(j) for j in mapped]))
        if got is not None:
            # ONE OPERATION ONCE: its atom map and its turn, to 1e-6.
            key = (tuple(got[1]), tuple(_np.round(got[0], 6).ravel() + 0.0))
            if key not in seen:
                seen.add(key)
                found.append(got)

    # THE POINTS A NEIGHBOUR IS TAKEN FROM: every atom, and along an axis
    # that repeats its neighbouring cells' images too.
    shifts = [_np.zeros(3)] if C is None else [
        sum(k * C[axis] for k, axis in zip(ks, repeating))
        for ks in itertools.product((-1, 0, 1), repeat=len(repeating))]

    shift_rows = _np.array(shifts)

    def neighbours(i):
        # Each other point's vector from atom i, its atom, nearest first.
        vectors = (reduced(r - r[i])[None, :, :]
                   + shift_rows[:, None, :]).reshape(-1, 3)
        atoms = _np.tile(_np.arange(n), len(shift_rows))
        lengths = _np.linalg.norm(vectors, axis=1)
        keep = _np.flatnonzero(lengths > tol_ang)
        order = keep[_np.argsort(lengths[keep], kind="stable")]
        return [(float(lengths[q]), int(atoms[q]), vectors[q]) for q in order]

    # A LINEAR STRUCTURE: every atom on one line no repeating axis leaves.
    whole = r[free[0]] + reduced(r - r[free[0]])
    centre = (m[free, None] * whole[free]).sum(0) / m[free].sum()
    spread = whole - centre
    far = int(_np.argmax(_np.linalg.norm(spread, axis=1)))
    if _np.linalg.norm(spread[far]) > tol_ang:
        u = spread[far] / _np.linalg.norm(spread[far])
        on_line = all(_np.linalg.norm(_np.cross(u, spread[i])) <= tol_ang
                      for i in range(n)) and (lattice is None or all(
                          _np.linalg.norm(_np.cross(u, a)) <= tol_ang
                          for a in lattice))
        if on_line:
            q = _np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9
                          else [0.0, 1.0, 0.0])
            q /= _np.linalg.norm(q)
            F = _np.column_stack([u, q, _np.cross(u, q)])
            ops = [F @ _np.array([[1, 0, 0], [0, _np.cos(a_), -_np.sin(a_)],
                                  [0, _np.sin(a_), _np.cos(a_)]]) @ F.T
                   for a_ in (0.0, 0.5 * _np.pi, _np.pi, 1.5 * _np.pi)]
            ops += [F @ _np.diag(f) @ F.T for f in ((1, 1, -1), (1, -1, 1),
                                                     (-1, 1, 1), (-1, -1, -1))]
            for R in ops:
                tried(R, centre - R @ centre, refit=False)
            return found

    # THE REFERENCE: an atom of the free atoms' rarest kind, and its two
    # nearest neighbours not in line with it.
    counts = {k: sum(1 for i in range(n) if kind[i] == k) for k in
              {kind[i] for i in free}}
    rare = min(counts, key=lambda k: (counts[k], min(
        i for i in free if kind[i] == k)))
    a = min(i for i in free if kind[i] == rare)
    near = neighbours(a)
    if not near:
        tried(_np.eye(3), _np.zeros(3))
        return found
    _, jb, v1 = near[0]
    rest = [x for x in near[1:] if _np.linalg.norm(_np.cross(v1, x[2]))
            > tol_ang * _np.linalg.norm(x[2])]
    if not rest:
        tried(_np.eye(3), _np.zeros(3))
        return found
    _, jc, v2 = rest[0]

    def frame(p, q, handed=1.0):
        e1 = p / _np.linalg.norm(p)
        e2 = q - (q @ e1) * e1
        e2 = e2 / _np.linalg.norm(e2)
        return _np.column_stack([e1, e2, handed * _np.cross(e1, e2)])

    here = frame(v1, v2)
    gap = float(_np.linalg.norm(v1 - v2))
    l1, l2 = float(_np.linalg.norm(v1)), float(_np.linalg.norm(v2))
    for a2 in (i for i in range(n) if kind[i] == kind[a]):
        around = [x for x in neighbours(a2) if x[0] <= max(l1, l2)
                  + 2 * tol_ang]
        for (d1, j1, w1), (d2, j2, w2) in itertools.permutations(around, 2):
            if (kind[j1] != kind[jb] or kind[j2] != kind[jc]
                    or abs(d1 - l1) > 2 * tol_ang
                    or abs(d2 - l2) > 2 * tol_ang
                    or abs(_np.linalg.norm(w1 - w2) - gap) > 4 * tol_ang
                    or _np.linalg.norm(_np.cross(w1, w2)) <= 1e-12):
                continue
            for handed in (1.0, -1.0):
                R = frame(w1, w2, handed) @ here.T
                tried(R, r[a2] - R @ r[a])
    return found


def degenerate_sets(modes, masses, positions, held, axis_kind, cell=None, *,
                    species):
    """THE MODES OF ONE FREQUENCY, by the structure's symmetry
    (`engines/vibration.md` § 4.5): two modes are of one set where some
    operation of the structure (:func:`symmetry_operations`) mixes them by
    more than :data:`SET_MIXING` -- ``D_kl = sum_A m_A L_k[pi(A)] . R L_l[A]``
    over the free atoms -- and the sets are the groups so joined.
    ``modes`` the canonical rows ``(n_modes, n_free, 3)`` over the free
    atoms (every atom not in ``held``, ascending); ``masses``, ``positions``
    and ``species`` (the labels the engine is handed) every atom's.
    Returns each set's 0-based mode indices, ascending, two or more, the
    sets in the order of their first mode."""
    import numpy as _np
    r = _np.asarray(positions, dtype=float).reshape(-1, 3)
    m = _np.asarray(masses, dtype=float).reshape(-1)
    free = free_atoms(len(r), sorted(int(i) for i in held))
    L = _np.asarray(modes, dtype=float).reshape(-1, len(free), 3)
    k = len(L)
    if k < 2:
        return []
    where = {a: i for i, a in enumerate(free)}
    weighted = (L * m[free][None, :, None]).reshape(k, -1)
    mixing = _np.zeros((k, k))
    for R, mapped in symmetry_operations(r, m, held, axis_kind, cell,
                                         species=species):
        # EACH MODE CARRIED BY THE OPERATION, its free atoms' rows moved to
        # their images', then its overlap with every mode -- one product.
        carried = _np.empty_like(L)
        carried[:, [where[mapped[a]] for a in free], :] = L @ R.T
        mixing = _np.maximum(mixing, _np.abs(
            weighted @ carried.reshape(k, -1).T))
    joined = (mixing > SET_MIXING) | (mixing.T > SET_MIXING)
    seen, sets = set(), []
    for start in range(k):
        if start in seen:
            continue
        group, todo = [], [start]
        while todo:
            i = todo.pop()
            if i in seen:
                continue
            seen.add(i)
            group.append(i)
            todo += [j for j in range(k) if j != i and joined[i, j]
                     and j not in seen]
        if len(group) > 1:
            sets.append(sorted(group))
    return sets


#: A DEGENERATE SET'S ROW'S KEYS (`engines/vibration.md` § 6.2), in its
#: order: its modes' numbers, their mean frequency and their spread -- the
#: one list :func:`degenerate_set_rows` builds a row by, which the reader
#: checks each row against (`spectra.results`) and the data file's set table
#: states (`spectra.datafile`).
DEGENERATE_SET_KEYS = ("modes", "frequency_cm1", "spread_cm1")


def degenerate_set_rows(sets, frequencies_cm1):
    """THE SETS AS A RESULT STATES THEM (`engines/vibration.md` § 6.2), a
    row each by :data:`DEGENERATE_SET_KEYS` -- each set's modes' numbers
    from 1, ascending, their mean frequency and highest less lowest, cm-1."""
    out = []
    for group in sets:
        nu = [float(frequencies_cm1[i]) for i in group]
        out.append(dict(zip(DEGENERATE_SET_KEYS, (
            [int(i) + 1 for i in group], sum(nu) / len(nu),
            max(nu) - min(nu)))))
    return out


def aligned_modes(rows, masses, sets, reference_rows, reference_masses,
                  reference_sets):
    """TWO CALCULATIONS' MODES, ONE BY ONE (`engines/vibration-record.md` § 6,
    ``aligned_to``): ``rows`` and ``reference_rows`` each side's canonical
    modes over its free atoms, ``(n_modes, n_free, 3)``, and ``masses`` and
    ``reference_masses`` those atoms' masses -- each mode made here a unit
    vector in its own masses' metric, ``sqrt(m) L / |sqrt(m) L|``; ``sets`` and
    ``reference_sets`` each side's degenerate sets, 0-based.

    1. Each mode to the reference's, one to one, so the total is largest
       (`scipy.optimize.linear_sum_assignment`), on each mode's weight in
       the span of the reference mode's set -- a set's members matched as a
       set, whatever turn either side chose.
    2. Each mode turned onto its match: a mode of no set by its overlap's
       sign; a set of ``rows`` as a whole by the orthogonal ``T`` nearest
       its overlap block with the modes it matched (``M = U S V^T``,
       ``T = V U^T``) -- only modes of one set ever mixed.
    3. Each match's overlap after the turn, with the reference's mode and
       with the span of the reference mode's set.

    Returns one row per reference mode, in its order: ``(matched, sources,
    coefficients, overlap, overlap_with_set)`` -- the 0-based mode of
    ``rows`` step 1 gave it, the modes it is made of and their
    coefficients; ``None`` for a reference mode left unmatched where
    ``rows`` holds fewer modes."""
    import numpy as _np
    from scipy.optimize import linear_sum_assignment

    def unit(L, m):
        L = _np.asarray(L, dtype=float)
        u = (L.reshape(len(L), -1, 3) * _np.sqrt(_np.asarray(
            m, dtype=float))[None, :, None]).reshape(len(L), -1)
        norms = _np.linalg.norm(u, axis=1)
        return u / _np.where(norms > 0, norms, 1.0)[:, None]
    A, B = unit(rows, masses), unit(reference_rows, reference_masses)
    n = len(B)
    O = A @ B.T
    block = {j: [j] for j in range(n)}
    for group in reference_sets:
        for j in group:
            block[j] = list(group)
    weight = _np.array([[float(_np.sum(O[k, block[j]] ** 2))
                         for j in range(n)] for k in range(len(A))])
    # THE SMALL SECOND TERM settles which member of a reference set a mode
    # takes where the weights tie -- the turn below then finds the best.
    rows_k, cols_j = linear_sum_assignment(-(weight + 1e-9 * _np.abs(O)))
    match = {int(j): int(k) for k, j in zip(rows_k, cols_j)}
    out = [None] * n
    for group in {tuple(g) for g in sets}:
        J = sorted(j for j, k in match.items() if k in group)
        K = [match[j] for j in J]
        if len(J) < 2:
            continue
        M = O[_np.ix_(K, J)]
        U, _, Vt = _np.linalg.svd(M)
        T = Vt.T @ U.T
        for i, j in enumerate(J):
            out[j] = (tuple(K), tuple(float(c) for c in T[i]))
    for j, k in match.items():
        if out[j] is None:
            sign = -1.0 if O[k, j] < 0 else 1.0
            out[j] = ((k,), (sign,))
    rows_out = []
    for j in range(n):
        if out[j] is None:
            rows_out.append(None)
            continue
        sources, coefficients = out[j]
        turned = _np.asarray(coefficients) @ A[list(sources)]
        overlap = float(turned @ B[j])
        with_set = float(_np.sqrt(_np.sum((B[block[j]] @ turned) ** 2)))
        rows_out.append((match[j], sources, coefficients, overlap, with_set))
    return rows_out


def thermo_temperatures(temperature_K):
    """The temperatures the viewer's curves run over -- :data:`THERMO_GRID_K`
    with the headline temperature added, sorted, so the curve passes through
    the headline number and the two cannot disagree."""
    return sorted(set(float(t) for t in THERMO_GRID_K)
                  | {float(temperature_K)})


def vibrational_thermo(freqs_cm1, temperature_K):
    """The harmonic vibrational sums at one temperature: ``(zpe, u_vib, s_vib)``
    in Hartree, Hartree and Hartree/K.

    Over the frequencies given -- every one a vibration, none imaginary:
    the caller has already removed the whole-body motions (R3) and left
    out an imaginary mode, which has no partition function.  The constants
    are the one home's (``constants.py``).  No frequencies give three
    zeros; ``T <= 0`` gives the T -> 0 limit -- the zero-point energy,
    which no temperature removes, with no thermal energy and no entropy.
    """
    import numpy as _np
    nu = _np.asarray(freqs_cm1, dtype=float).reshape(-1)
    w = nu * (1.0 / HARTREE_CM1)
    T = float(temperature_K)
    if w.size == 0:
        return 0.0, 0.0, 0.0
    zpe = float(0.5 * w.sum())
    if T <= 0.0:
        return zpe, 0.0, 0.0
    # EACH MODE'S MEAN QUANTA, the one occupation rule (`oscillator`), and
    # hbar omega / k_B T by the same constant it reads.
    n = bose_einstein_mean_quanta(nu, T)
    x = nu * CM1_KELVIN / T
    u = float((w * n).sum())
    s = float(BOLTZMANN_HARTREE_K * ((x * n - _np.log1p(-_np.exp(-x))).sum()))
    return zpe, u, s


#: THE THERMOCHEMISTRY GRID'S KEYS, in the order every grid states them
#: (`engines/vibration.md` § 4.7, § 6.2): each temperature, and at each the
#: zero-point energy, the thermal vibrational energy (the zero-point energy
#: left out), and the enthalpy, entropy and free energy as the regime sums
#: them -- the one list :func:`thermo_grid` builds a grid by, and the data
#: file's grid table states (`spectra.datafile`).
THERMO_GRID_KEYS = ("temperatures_K", "zpe_eh", "u_vib_eh", "h_eh", "s_eh_k",
                    "g_eh")


def thermo_grid(temperatures_K, row_at):
    """THE THERMOCHEMISTRY OVER TEMPERATURE -- the one assembly of a
    result's ``thermo.grid`` (`engines/vibration.md` § 4.7, § 6.2), both
    regimes': the vibrational-only one (:func:`vibrational_thermo_grid`) and
    the PySCF script's full RRHO, imported from ``mb_pyscf.pyz``.
    ``row_at(T)`` gives the numbers at each temperature BY NAME -- a
    mapping of every key of :data:`THERMO_GRID_KEYS` but
    ``temperatures_K``, so no row is read by its position and a number
    under the wrong name cannot pass; a row naming other keys is refused
    (:class:`ValueError`, both sets named).  The grid is ``{key: list}``
    over :data:`THERMO_GRID_KEYS`, ``temperatures_K`` in the order given."""
    grid = {key: [] for key in THERMO_GRID_KEYS}
    named = THERMO_GRID_KEYS[1:]
    for T in temperatures_K:
        T = float(T)
        row = row_at(T)
        if set(row) != set(named):
            raise ValueError(
                f"a thermochemistry row at {T:g} K names {sorted(row)}; a "
                f"grid's row names {sorted(named)}")
        grid["temperatures_K"].append(T)
        for key in named:
            grid[key].append(float(row[key]))
    return grid


def vibrational_thermo_grid(freqs_cm1, temperatures_K, e_ref_eh):
    """The vibrational-only curves a viewer draws, at each temperature
    (:func:`thermo_grid`).

    ``h = e_ref + zpe + u_vib`` and ``g = h - T s``: the harmonic sums above
    a reference energy (the electronic energy when one is reported, zero
    when it is not), with NO ``kT`` term -- that is the ideal gas's ``pV``,
    which a system with atoms held has no claim to.  One home for the
    sums, so the PySCF script's grid and the SIESTA run's analysis's cannot
    differ
    (:func:`vibrational_only_thermo`, which both call).
    """
    def row_at(T):
        z, u, s = vibrational_thermo(freqs_cm1, T)
        h = float(e_ref_eh) + z + u
        return {"zpe_eh": z, "u_vib_eh": u, "h_eh": h, "s_eh_k": s,
                "g_eh": h - T * s}
    return thermo_grid(temperatures_K, row_at)


def thermo_block(regime, temperature_K, pressure_atm, grid, *, n_modes,
                 n_imag_excluded, n_rigid, note):
    """A RESULT'S THERMOCHEMISTRY BLOCK (`engines/vibration.md` § 6.2), on both
    routes: the headline is a row of ``grid``, every number of it, at
    ``temperature_K``."""
    k = grid["temperatures_K"].index(float(temperature_K))
    return {
        "regime": regime,
        "temperature_K": float(temperature_K),
        "pressure_atm": pressure_atm,
        "zpe_eh": grid["zpe_eh"][k],
        "h_eh": grid["h_eh"][k],
        "s_eh_k": grid["s_eh_k"][k],
        "g_eh": grid["g_eh"][k],
        "n_modes": int(n_modes),
        "n_imag_excluded": int(n_imag_excluded),
        "n_rigid_removed": int(n_rigid),
        "note": note,
        "grid": grid,
    }


def vibrational_only_thermo(freqs_cm1, has_imag, temperature_K, *,
                            e_ref_eh=None, n_rigid, why):
    """THE VIBRATIONAL-ONLY THERMOCHEMISTRY BLOCK of a result
    (`engines/vibration.md` § 4.7), the one assembly every route that has
    such a block calls: the harmonic vibrational contributions of the free
    atoms over the modes given -- an imaginary one (``has_imag``) left out
    and counted -- above ``e_ref_eh``, the electronic energy where the route
    reports one (else none, zero), the headline a row of the grid at
    ``temperature_K`` (:func:`vibrational_thermo_grid`); no pressure enters.
    ``n_rigid`` is the count of whole-body motions removed; ``why`` the
    reason the answer is vibrational-only, said in its note."""
    kept = [float(f) for f, imag in zip(freqs_cm1, has_imag) if not imag]
    grid = vibrational_thermo_grid(kept, thermo_temperatures(temperature_K),
                                   0.0 if e_ref_eh is None else e_ref_eh)
    above = "" if e_ref_eh is None else ", above the electronic energy"
    return thermo_block(
        "vibrational-only", temperature_K, None, grid,
        n_modes=len(list(freqs_cm1)),
        n_imag_excluded=sum(1 for imag in has_imag if imag),
        n_rigid=n_rigid,
        note=(f"The harmonic VIBRATIONAL contributions of the free atoms "
                 f"at this temperature{above} -- ZPE, U_vib, S_vib and F_vib "
                 f"= ZPE + U_vib - T*S_vib -- the headline and the grid "
                 f"alike, because {why}.  Good for the zero-point and "
                 f"vibrational free-energy correction of one structure "
                 f"against another computed the same way; not the free "
                 f"energy of the system: no translation or rotation is "
                 f"added and no pressure enters.  "
                 f"{LOW_MODES_CAVEAT[:1].upper()}{LOW_MODES_CAVEAT[1:]}; "
                 f"the whole-body motions of the free atoms were removed "
                 f"before diagonalising"))


#: WHAT A HARMONIC THERMOCHEMISTRY'S ENTROPY IS WORTH (`engines/vibration.md`
#: § 4.7) -- the one caveat both regimes' notes say: the vibrational-only
#: block's (:func:`vibrational_only_thermo`) and the PySCF script's full
#: RRHO's.
LOW_MODES_CAVEAT = (f"modes below about 100 {UNIT_ON_A_PAGE['cm-1']} -- "
                    "torsions, hindered "
                    "rotations, an adsorbate's frustrated translations and "
                    "rotations -- are anharmonic in practice and carry most "
                    "of S_vib, so the entropy is the least reliable number")


#: The temperatures the viewer's curves run over -- a documented
#: presentation default, not a scientific knob (the headline temperature
#: is the knob): 50-1500 K in 30 points, wide enough to show the trend and
#: free to compute.  Both writers take it from here and add the headline
#: temperature to it, so the curve passes through the headline number.
THERMO_GRID_K = tuple(float(x) for x in
                      __import__("numpy").linspace(50.0, 1500.0, 30))


#: THE MODES' OWN TEMPERATURES BELOW THE GRID (`engines/vibration-record.md`
#: § 3; the user, 2026-11-23: "Add 0 K and low ones") -- where a junction is
#: measured, 4-77 K, and a soft mode's spread changes most.
MODE_TEMPERATURES_BELOW_GRID_K = (0.0, 4.0, 10.0, 20.0, 30.0, 40.0)


def mode_temperatures(temperature_K, stated_k=None) -> list:
    """THE MODES' TEMPERATURES -- what a result states each mode's spread
    and mean quanta at (`engines/vibration.md` § 6.6,
    `engines/vibration-record.md` § 3): ``stated_k``, the list a result states,
    its own and kept; else today's list,
    :data:`MODE_TEMPERATURES_BELOW_GRID_K`, the thermochemistry grid's
    (:func:`thermo_temperatures`) and the record's ``temperature_K``
    -- ascending, each once; without the record's own where it states none.
    A later list changes new files only."""
    if stated_k is not None:
        return [float(t) for t in stated_k]
    grid = (thermo_temperatures(temperature_K) if temperature_K is not None
            else [float(t) for t in THERMO_GRID_K])
    return sorted(set(MODE_TEMPERATURES_BELOW_GRID_K) | set(grid))


__all__ = ["rigid_motions", "mode_count", "vibrational_modes", "free_block",
           "over_atoms", "modes_of_block", "signed_omega", "eigenvalues_of",
           "frequencies_cm1", "display_form", "SIGN_TIE_RTOL", "signs_fixed",
           "SYMMETRY_TOL_ANG", "SET_MIXING", "symmetry_operations",
           "degenerate_sets", "DEGENERATE_SET_KEYS", "degenerate_set_rows",
           "aligned_modes",
           "thermo_temperatures",
           "vibrational_thermo", "THERMO_GRID_KEYS", "thermo_grid",
           "vibrational_thermo_grid", "vibrational_only_thermo",
           "LOW_MODES_CAVEAT", "THERMO_GRID_K",
           "MODE_TEMPERATURES_BELOW_GRID_K", "mode_temperatures"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.atom_permutation", "molbuilder.constants",
                "molbuilder.oscillator", "molbuilder.units")
