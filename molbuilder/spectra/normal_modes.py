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
(`runwrap.members`, `engines/vibration.md` § 5.11, part 3) -- both where
this package is not installed, so it imports only the ``constants``, the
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

THE MODES' TEMPERATURES live here too, beside the thermochemistry's grid
they extend (:func:`mode_temperatures`, `engines/vibration.md` § 6.6,
§ 6.11, part 3): the list a result states each mode's spread and mean quanta
at, asked by the derived values' writer and reader (`spectra.derived`) and
by a result's modes (`spectra.results`).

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
    `Vibration.with_masses` at others (§ 6.11, part 6)."""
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
    sums, so the PySCF script's grid and the SIESTA finish's cannot differ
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


#: THE MODES' OWN TEMPERATURES BELOW THE GRID (`engines/vibration.md`
#: § 6.11, part 3; the user, 2026-11-23: "Add 0 K and low ones") -- where a
#: junction is measured, 4-77 K, and a soft mode's spread changes most.
MODE_TEMPERATURES_BELOW_GRID_K = (0.0, 4.0, 10.0, 20.0, 30.0, 40.0)


def mode_temperatures(temperature_K, stated_k=None) -> list:
    """THE MODES' TEMPERATURES -- what a result states each mode's spread
    and mean quanta at (`engines/vibration.md` § 6.6, § 6.11, part 3):
    ``stated_k``, the list a result states, its own and kept; else today's
    list, :data:`MODE_TEMPERATURES_BELOW_GRID_K`, the thermochemistry
    grid's (:func:`thermo_temperatures`) and the record's ``temperature_K``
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
           "thermo_temperatures",
           "vibrational_thermo", "THERMO_GRID_KEYS", "thermo_grid",
           "vibrational_thermo_grid", "vibrational_only_thermo",
           "LOW_MODES_CAVEAT", "THERMO_GRID_K",
           "MODE_TEMPERATURES_BELOW_GRID_K", "mode_temperatures"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.atom_permutation", "molbuilder.constants",
                "molbuilder.oscillator", "molbuilder.units")
