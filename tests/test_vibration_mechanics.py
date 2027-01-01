"""A harmonic mode's mechanics, `vibration`, against the science's closed forms
(`science/vibrational-averaging.md` § 2b.5; `engines/vibration-record.md`
§ 7).  Every expected number comes from the theory -- the oscillator's
eigenfunctions, Mehler's sum, Gauss quadrature -- or from CODATA's constants (`scipy.constants`), never from
molbuilder's own constants; where a row holds two of molbuilder's answers
together, it is to the relation the science or the contract states between
them (Mehler's sum and the hot limit, science § 2b.3; the record's
temperature, `engines/vibration-record.md` § 9, item 6).  The end-to-end
row, a real PySCF H2, is `test_vibration_mechanics_e2e.py`.

WHY THE INPUT IS TYPED: a mode here is the science's own -- H2's stretch at
4400 cm-1, a spring between two masses -- whose every number is known on
paper; no run makes a mode whose answers a test knows in advance.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import constants as codata
from scipy import integrate, special

from molbuilder import vibration as V
# the generic tools as a person's script reaches them (`engines/vibration-
# frames.md` § 9): a mode's state is a chain or a distribution bound to it
from molbuilder.postprocess import Oscillator, dist, oscillator, states
from molbuilder.spectra.activity import read_share
from molbuilder.spectra.normal_modes import frequencies_cm1
from molbuilder.spectra.results import result_modes
from molbuilder.units import whole_number
from support.model_vibration import (M_D, SPRINGS_WATER_MASSES,
                                     SPRINGS_WATER_POSITIONS, model_springs,
                                     springs_pyramid, springs_water)

AMU_KG = codata.physical_constants["atomic mass constant"][0]
BOHR_M = codata.physical_constants["Bohr radius"][0]
HARTREE_J = codata.physical_constants["Hartree energy"][0]
M_H = 1.008                          # hydrogen's standard atomic weight, amu


def omega_si(nu_cm1: float) -> float:
    return 2.0 * math.pi * codata.c * nu_cm1 * 100.0


def q_zp_codata(nu_cm1: float) -> float:
    """``sqrt(hbar / 2 omega)`` in amu½·Å, from CODATA."""
    return math.sqrt(codata.hbar / (2.0 * omega_si(nu_cm1)) / AMU_KG) * 1e10


def mode_of(*, index_1based, frequency_cm1, has_imag,
            eigenvector_canonical_per_amu12, free_atom_idxs, masses_amu,
            element_symbols, positions_ang, record_temperature_k=None,
            species_labels=(), regions=None, mode_temperatures_k=()):
    """A mode built as the result's reader builds it -- through its
    `vibration.Vibration`, which holds what every mode shares."""
    return V.Vibration(
        modes=(V.Mode(index_1based=index_1based, frequency_cm1=frequency_cm1,
                      has_imag=has_imag,
                      eigenvector_canonical_per_amu12=np.asarray(
                          eigenvector_canonical_per_amu12, dtype=float)),),
        free_atom_idxs=tuple(free_atom_idxs), masses_amu=masses_amu,
        element_symbols=tuple(element_symbols), positions_ang=positions_ang,
        record_temperature_k=record_temperature_k,
        species_labels=tuple(species_labels), regions=dict(regions or {}),
        mode_temperatures_k=tuple(mode_temperatures_k)).modes[0]


def h2_mode(nu_cm1: float = 4400.0, temperature_k=None) -> V.Mode:
    """H2's stretch along z: each atom ``±1/sqrt(2 m)``, the canonical form
    (``sum m |L|^2 = 1``)."""
    a = 1.0 / math.sqrt(2.0 * M_H)
    return mode_of(index_1based=1, frequency_cm1=nu_cm1, has_imag=False,
                   eigenvector_canonical_per_amu12=np.array([[0.0, 0.0, a],
                                                             [0.0, 0.0, -a]]),
                   free_atom_idxs=(0, 1),
                   masses_amu=np.array([M_H, M_H]), element_symbols=("H", "H"),
                   positions_ang=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.741]]),
                   record_temperature_k=temperature_k)


# --------------------------------------------------------------------- #
#  The zero-point amplitude, and each atom's move (§ 2b.1, § 2b.2)       #
# --------------------------------------------------------------------- #

def test_h2s_zero_point_amplitude_and_its_bond_move_are_the_textbooks():
    """§ 2b.2, H2 worked: at 4400 cm-1 ``Q_zp = 0.0619`` amu½·Å; at it
    each atom moves 0.0436 Å and the bond changes by ``Q_zp/sqrt(mu)``, the
    textbook zero-point amplitude ``sqrt(hbar / 2 mu omega)``, each atom's
    move the largest."""
    mode = h2_mode()
    q = mode.zero_point_amplitude_amu12_ang
    assert q == pytest.approx(q_zp_codata(4400.0), rel=1e-7)
    assert round(q, 4) == 0.0619
    u = mode.displacement(zero_point_amplitudes=1.0)
    mu_kg = M_H / 2.0 * AMU_KG
    bond = math.sqrt(codata.hbar / (2.0 * mu_kg * omega_si(4400.0))) * 1e10
    assert np.linalg.norm(u[0] - u[1]) == pytest.approx(bond, rel=1e-7)
    assert np.linalg.norm(u, axis=1) == pytest.approx([bond / 2] * 2, rel=1e-7)
    assert round(float(np.linalg.norm(u[0])), 4) == 0.0436
    assert mode.largest_zero_point_move_ang == pytest.approx(bond / 2,
                                                             rel=1e-7)


def test_the_largest_zero_point_move_is_an_atoms_whole_move_on_any_axis():
    """`engines/vibration-record.md` § 3: the largest zero-point move is the length of the atom's
    move that is longest -- for H2 at 4400 cm-1 half the bond's
    ``sqrt(hbar / 2 mu omega)`` -- whichever way the bond points; the
    one door the record and the script door both ask
    (`vibration.largest_zero_point_move_ang`).  H2 along (1, 1, 1)/sqrt(3).
    THE SILENT FAILURE: the largest single coordinate taken for the move,
    which a bond along an axis cannot tell apart."""
    a = 1.0 / math.sqrt(2.0 * M_H)
    n = np.ones(3) / math.sqrt(3.0)
    mu_kg = M_H / 2.0 * AMU_KG
    bond = math.sqrt(codata.hbar / (2.0 * mu_kg * omega_si(4400.0))) * 1e10
    assert V.largest_zero_point_move_ang(
        4400.0, False, np.array([a * n, -a * n])) == pytest.approx(
            bond / 2, rel=1e-7)


def test_a_spring_between_two_masses_moves_as_the_two_body_problem_says():
    """§ 2b.5: a harmonic diatomic built from a spring constant ``k`` and two
    masses, through the road's own assembly of a result's modes
    (`results.result_modes`, `engines/vibration.md` § 4.5): its frequency
    ``sqrt(k/mu)``; at ``Q_zp`` the atoms move ``m2/M`` and ``m1/M`` of
    ``Q_zp/sqrt(mu)`` in opposite directions, the centre of mass still; the
    move projects back to ``Q_zp``; its harmonic energy is
    ``omega^2 Q^2 / 2``; each atom's share of the motion ``m2/M`` and
    ``m1/M`` (the kinetic energy's, `engines/vibration-record.md` § 3), and Gaussian's reduced
    mass ``1 / sum |L|^2 = m1 m2 M / (m1^2 + m2^2)``.  THE SILENT FAILURES: a
    share weighted by the displacement alone, handing the light atom the
    mode; a reduced mass by another convention, which a person comparing
    with Gaussian's output reads as a wrong number."""
    k_si, m1, m2 = 1900.0, 12.000, 15.995           # a C=O spring, N/m
    k_au = k_si * BOHR_M ** 2 / HARTREE_J
    z = np.diag([0.0, 0.0, 1.0])
    hessian = np.zeros((2, 2, 3, 3))
    hessian[0, 0] = hessian[1, 1] = k_au * z
    hessian[0, 1] = hessian[1, 0] = -k_au * z
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]])
    stated = result_modes(hessian, [m1, m2], positions, [],
                          ("isolated",) * 3, species=["C", "O"])
    assert len(stated.modes) == 1
    stretch = stated.modes[0]
    nu = stretch.frequency_cm1
    mu_kg = m1 * m2 / (m1 + m2) * AMU_KG
    assert nu == pytest.approx(math.sqrt(k_si / mu_kg)
                               / (2 * math.pi * codata.c) / 100.0, rel=1e-6)
    mode = mode_of(index_1based=stretch.index_1based, frequency_cm1=nu,
                   has_imag=stretch.has_imag,
                   eigenvector_canonical_per_amu12=(
                       stretch.eigenvector_canonical),
                   free_atom_idxs=stated.free_atom_idxs,
                   masses_amu=np.array([m1, m2]),
                   element_symbols=("C", "O"), positions_ang=positions)
    q_zp = mode.zero_point_amplitude_amu12_ang
    u = mode.displacement(zero_point_amplitudes=1.0)
    reach = q_zp / math.sqrt(m1 * m2 / (m1 + m2))
    total = m1 + m2
    assert np.linalg.norm(u, axis=1) == pytest.approx(
        [m2 / total * reach, m1 / total * reach], rel=1e-9)
    assert float(np.dot(u[0], u[1])) < 0.0
    assert m1 * u[0] + m2 * u[1] == pytest.approx(np.zeros(3), abs=1e-15)
    assert mode.coordinate(u) == pytest.approx(q_zp, rel=1e-12)
    q = 0.137                                       # any coordinate
    u_bohr = mode.displacement(q) * 1e-10 / BOHR_M
    energy = 0.5 * np.einsum("ai,abij,bj->", u_bohr, hessian, u_bohr)
    q_bohr = q * 1e-10 / BOHR_M
    omega2_au = k_au / (m1 * m2 / (m1 + m2))       # k / mu, Eh/(Bohr^2 amu)
    assert energy == pytest.approx(0.5 * omega2_au * q_bohr ** 2, rel=1e-9)
    # THE TWO-BODY SPRING, by Gaussian's convention (`engines/vibration-record.md` § 3): each
    # atom's share of the motion the OTHER's mass over the total -- the
    # lighter carbon carries more -- and mu = m1 m2 (m1 + m2) / (m1^2 + m2^2)
    assert mode.motion_share == pytest.approx([m2 / total, m1 / total],
                                              rel=1e-9)
    assert mode.reduced_mass_amu == pytest.approx(
        m1 * m2 * total / (m1 ** 2 + m2 ** 2), rel=1e-9)


def test_moves_laid_out_other_than_a_row_per_atom_are_refused():
    """§ 2b.2: ``Q = sum_A m_A L_A . u_A`` pairs each atom's move with its
    row; moves laid out otherwise -- an x, a y and a z row over the atoms,
    as numbers as many -- are refused, never paired with the wrong atoms
    into a wrong coordinate."""
    mode = h2_mode()
    with pytest.raises(ValueError, match="a row of x, y, z per atom"):
        mode.coordinate(mode.displacement(0.05).T)


def test_the_reduced_mass_and_force_constant_are_as_gaussian_prints_them():
    """`engines/vibration-record.md` § 3, Gaussian's convention [Ochterski1999]: ``mu = 1 /
    sum_A |L_A|^2`` -- for H2's stretch the atom's own mass, 1.008 amu --
    and ``k = mu omega^2`` in mdyn/Å (100 N/m) from
    CODATA; an imaginary mode's ``k`` positive, ``mu |omega|^2``, as Gaussian
    prints it; a mode with no motion has neither, ``None`` -- the record's
    ``null``.  THE SILENT FAILURE: a unit off by the 100 between N/m and
    mdyn/Å, or the two-body reduced mass, either a plausible number beside
    Gaussian's."""
    mode = h2_mode()
    assert mode.reduced_mass_amu == pytest.approx(M_H, rel=1e-12)
    k_n_per_m = M_H * AMU_KG * omega_si(4400.0) ** 2
    assert mode.force_constant_mdyn_per_ang == pytest.approx(
        k_n_per_m / 100.0, rel=1e-8)
    imaginary = mode_of(index_1based=1, frequency_cm1=-4400.0, has_imag=True,
                        eigenvector_canonical_per_amu12=(
                            h2_mode().eigenvector_canonical_per_amu12),
                        free_atom_idxs=(0, 1), masses_amu=h2_mode().masses_amu,
                        element_symbols=("H", "H"),
                        positions_ang=h2_mode().positions_ang)
    assert imaginary.force_constant_mdyn_per_ang == pytest.approx(
        k_n_per_m / 100.0, rel=1e-8)
    still = mode_of(index_1based=1, frequency_cm1=4400.0, has_imag=False,
                    eigenvector_canonical_per_amu12=np.zeros((2, 3)),
                    free_atom_idxs=(0, 1), masses_amu=h2_mode().masses_amu,
                    element_symbols=("H", "H"),
                    positions_ang=h2_mode().positions_ang)
    assert (still.reduced_mass_amu, still.force_constant_mdyn_per_ang) == (
        None, None)


def test_the_shares_sum_by_element_label_and_region():
    """`engines/vibration-record.md` § 3 and § 6: each free atom's share summed by its element, its
    species label as written, or each of the structure's region labels as
    written (they may overlap) -- the three alike, largest first, a group
    holding no free atom left out (a held atom adds nothing to any), a mode
    with no motion ``{}``.  THE SILENT FAILURES: a label's two atoms merged
    into their element, or a region summed over atoms it does not hold."""
    a = 1.0 / math.sqrt(2.0 * M_H)
    mode = mode_of(index_1based=1, frequency_cm1=4400.0, has_imag=False,
                   eigenvector_canonical_per_amu12=np.array([[0.0, 0.0, a],
                                                             [0.0, 0.0, -a]]),
                   free_atom_idxs=(1, 2),
                   masses_amu=np.array([196.97, M_H, M_H]),
                   element_symbols=("Au", "H", "H"),
                   positions_ang=np.zeros((3, 3)),
                   species_labels=("Au1", "H1", "H2"),
                   regions={"L-electrode": (0,), "bridge": (1, 2)})
    assert mode.motion_share == pytest.approx([0.5, 0.5])
    assert mode.motion_shares(by="element") == pytest.approx({"H": 1.0})
    assert mode.motion_shares(by="label") == pytest.approx(
        {"H1": 0.5, "H2": 0.5})
    regions = {"L-electrode": (0,), "bridge": (1, 2), "H1 side": (1,)}
    mode = mode_of(index_1based=1, frequency_cm1=4400.0, has_imag=False,
                   eigenvector_canonical_per_amu12=(
                       mode.eigenvector_canonical_per_amu12),
                   free_atom_idxs=(1, 2), masses_amu=mode.masses_amu,
                   element_symbols=mode.element_symbols,
                   positions_ang=mode.positions_ang,
                   species_labels=mode.species_labels, regions=regions)
    by_region = mode.motion_shares(by="region")
    assert by_region == pytest.approx({"bridge": 1.0, "H1 side": 0.5})
    assert list(by_region) == ["bridge", "H1 side"]
    still = replace(mode, eigenvector_canonical_per_amu12=np.zeros((2, 3)))
    assert [still.motion_shares(by=b) for b in ("element", "label",
                                                "region")] == [{}, {}, {}]


def test_a_modes_thermal_row_is_its_spread_at_each_temperature():
    """`engines/vibration-record.md` § 3: the record's spread and mean quanta at the modes' own
    temperatures -- 0, 4, 10, 20, 30 and 40 K below the thermochemistry
    grid, the grid's (`engines/vibration.md` § 4.7), and the record's own, ascending, each once --
    the spread ``Q_zp sqrt(coth(h c nu / 2 k_B T))`` and the mean quanta
    ``1 / (exp(h c nu / k_B T) - 1)`` from CODATA, an imaginary mode's none
    and no largest zero-point move.  THE SILENT FAILURES: a temperature
    missing from the list or one too many; the quanta and the spread
    swapped; an imaginary mode handed a thermal state it does not have."""
    from molbuilder.spectra.normal_modes import mode_temperatures
    grid = np.linspace(50.0, 1500.0, 30)    # `engines/vibration.md` § 4.7: 50-1500 K in 30 points
    assert mode_temperatures(298.15) == pytest.approx(sorted(
        {0.0, 4.0, 10.0, 20.0, 30.0, 40.0, 298.15} | set(grid)), abs=1e-9)
    nu = 700.0
    mode = mode_of(index_1based=1, frequency_cm1=nu, has_imag=False,
                   eigenvector_canonical_per_amu12=(
                       h2_mode().eigenvector_canonical_per_amu12),
                   free_atom_idxs=(0, 1), masses_amu=h2_mode().masses_amu,
                   element_symbols=("H", "H"),
                   positions_ang=h2_mode().positions_ang,
                   mode_temperatures_k=(0.0, 298.15))
    x = codata.h * codata.c * nu * 100.0 / (codata.k * 298.15)
    row = mode.thermal
    assert row["temperature_k"] == [0.0, 298.15]
    assert row["thermal_spread_amu12_ang"] == pytest.approx(
        [q_zp_codata(nu), q_zp_codata(nu) * math.sqrt(1.0 / math.tanh(x / 2))],
        rel=1e-7)
    assert row["mean_quanta"] == pytest.approx([0.0, 1.0 / math.expm1(x)],
                                               rel=1e-8, abs=1e-15)
    with pytest.raises(ValueError, match="positive frequency"):
        oscillator.bose_einstein_mean_quanta(-700.0, 298.15)
    imaginary = replace(mode, frequency_cm1=-700.0, has_imag=True)
    assert imaginary.thermal == {"temperature_k": [0.0, 298.15],
                                 "thermal_spread_amu12_ang": None,
                                 "mean_quanta": None}
    assert imaginary.largest_zero_point_move_ang is None


def test_a_mode_at_another_frequency_keeps_its_pattern():
    """§ 2b.1: ``Q_zp`` from any frequency, the mode's pattern kept."""
    scaled = h2_mode().with_frequency(4400.0 * 0.96)
    assert scaled.zero_point_amplitude_amu12_ang == pytest.approx(
        q_zp_codata(4400.0 * 0.96), rel=1e-7)
    assert np.array_equal(scaled.eigenvector_canonical_per_amu12,
                          h2_mode().eigenvector_canonical_per_amu12)


# --------------------------------------------------------------------- #
#  The Raman step each optical call is pushed by                        #
#  (`engines/vibration-siesta-run.md` § 3, `engines/vibration-raman.md`  #
#  § 1)                                                                 #
# --------------------------------------------------------------------- #

#: SIESTA's force-constant displacement, 0.04 Bohr, in Å from CODATA.
DELTA_FC_ANG = 0.04 * BOHR_M * 1e10

#: A row per rule and mode: the rule asked, whether H2's stretch is the
#: imaginary one, the fraction, the rule the mode takes, and the step in
#: words.
_RAMAN_STEPS = {
    "the force-constant displacement": (
        "force_constant_step", False, None, "force_constant_step",
        "the force-constant displacement, 0.02117 Å for each mode's "
        "most-moving atom"),
    "half a zero-point amplitude": (
        "zero_point_fraction", False, 0.5, "zero_point_fraction",
        "half of each mode's zero-point amplitude"),
    "an imaginary mode under the zero-point rule": (
        "zero_point_fraction", True, 0.5, "force_constant_step",
        "half of each mode's zero-point amplitude (mode 1, imaginary, with no "
        "zero-point amplitude: the force-constant displacement, 0.02117 Å for "
        "each mode's most-moving atom)"),
    "half a zero-point amplitude, a number numpy holds": (
        "zero_point_fraction", False, np.float32(0.5), "zero_point_fraction",
        "half of each mode's zero-point amplitude"),
    "twice a zero-point amplitude": (
        "zero_point_fraction", False, 2.0, "zero_point_fraction",
        "2 times each mode's zero-point amplitude"),
}


@pytest.mark.parametrize("row", list(_RAMAN_STEPS))
def test_each_modes_raman_step_is_its_rules_closed_form(row):
    """`engines/vibration-siesta-run.md` § 3: under ``force_constant_step`` ``dQ = delta / max_A
    |L_A|`` -- the atom that moves most moved ``delta``, here each hydrogen's
    ``|L| = 1/sqrt(2 m)``; under ``zero_point_fraction`` ``dQ = f Q_zp`` at
    the mode's own frequency, ``Q_zp = sqrt(hbar / 2 omega)`` from CODATA;
    an imaginary mode, which has no zero-point amplitude, takes ``delta /
    max_A |L_A|`` -- the rule each mode took returned beside its step, and
    the step's words naming the imaginary mode.  THE SILENT FAILURE: an
    imaginary mode pushed by a width it has not got -- its |frequency|'s --
    while the words say it took the force-constant displacement."""
    rule, imaginary, fraction, taken, words = _RAMAN_STEPS[row]
    mode = _imaginary_h2() if imaginary else h2_mode()
    dq, took = V.raman_step_q(
        rule, mode.eigenvector_canonical_per_amu12, delta_ang=DELTA_FC_ANG,
        frequency_cm1=mode.frequency_cm1, has_imag=mode.has_imag,
        zero_point_fraction=fraction)
    assert took == taken
    assert dq == pytest.approx(
        fraction * q_zp_codata(4400.0) if taken == "zero_point_fraction"
        else DELTA_FC_ANG * math.sqrt(2.0 * M_H), rel=1e-7)
    assert V.raman_step_words(
        rule, delta_ang=DELTA_FC_ANG, zero_point_fraction=fraction,
        imaginary_modes=[1] if imaginary else []) == words


#: A row per step that is no rule's: the rule asked, its fraction, and the
#: words both doors refuse it in (`engines/vibration-raman.md` § 1).
_RAMAN_STEPS_REFUSED = {
    "a rule that is not one": (
        "half_a_width", 0.5,
        "the Raman step is one of force_constant_step, zero_point_fraction, "
        "not 'half_a_width'"),
    "the zero-point rule with no fraction": (
        "zero_point_fraction", None,
        "the Raman step 'zero_point_fraction' takes a zero-point fraction "
        "above 0, not None"),
    "the zero-point rule at a fraction of 0": (
        "zero_point_fraction", 0.0,
        "the Raman step 'zero_point_fraction' takes a zero-point fraction "
        "above 0, not 0.0"),
    "the zero-point rule at a truth value": (
        "zero_point_fraction", True,
        "the Raman step 'zero_point_fraction' takes a zero-point fraction "
        "above 0, not True"),
    "the zero-point rule at a fraction in words": (
        "zero_point_fraction", "0.5",
        "the Raman step 'zero_point_fraction' takes a zero-point fraction "
        "above 0, not '0.5'"),
}


@pytest.mark.parametrize("row", list(_RAMAN_STEPS_REFUSED))
def test_a_raman_step_that_is_no_rules_is_refused_by_both_its_doors(row):
    """`engines/vibration-raman.md` § 1: a rule not one of the two, or the zero-point rule
    without a fraction above 0, is refused by name -- by the step's push
    (`raman_step_q`) and by its words (`raman_step_words`), in the same
    words.  THE SILENT FAILURE: a step no rule takes said as the
    force-constant displacement, or a bare TypeError for a fraction left
    out."""
    rule, fraction, words = _RAMAN_STEPS_REFUSED[row]
    mode = h2_mode()
    with pytest.raises(ValueError) as pushed:
        V.raman_step_q(rule, mode.eigenvector_canonical_per_amu12,
                       delta_ang=DELTA_FC_ANG,
                       frequency_cm1=mode.frequency_cm1,
                       has_imag=mode.has_imag, zero_point_fraction=fraction)
    with pytest.raises(ValueError) as said:
        V.raman_step_words(rule, delta_ang=DELTA_FC_ANG,
                           zero_point_fraction=fraction)
    assert (str(pushed.value), str(said.value)) == (words, words)


#: A row per step and the calls' states: the rule, its fraction, the
#: imaginary mode's two sides as its run's calls say them (+dQ, -dQ; mode 2,
#: H2's stretch, done on both), and the modes computed the rule could not
#: take (1 the imaginary one).
_STEP_NOT_TAKEN = {
    "the force-constant step, the imaginary mode computed": (
        "force_constant_step", None, ("done", "done"), []),
    "half a zero-point amplitude, the imaginary mode computed": (
        "zero_point_fraction", 0.5, ("done", "done"), [1]),
    "half a zero-point amplitude, the imaginary mode left out": (
        "zero_point_fraction", 0.5, ("left out", "left out"), []),
    "half a zero-point amplitude, the imaginary mode with one side left out": (
        "zero_point_fraction", 0.5, ("done", "left out"), []),
    "half a zero-point amplitude, a side of the imaginary mode failed at a "
    "stop": (
        "zero_point_fraction", 0.5, ("done", "failed"), []),
    "half a zero-point amplitude, a side of the imaginary mode not run at a "
    "stop": (
        "zero_point_fraction", 0.5, ("done", "not run"), []),
    "half a zero-point amplitude, a side of the imaginary mode not ended "
    "while its run goes": (
        "zero_point_fraction", 0.5, ("done", "running"), [1]),
}


@pytest.mark.parametrize("row", list(_STEP_NOT_TAKEN))
def test_the_modes_the_step_could_not_take_are_the_imaginary_computed_ones(
        row):
    """`engines/vibration-siesta-run.md` § 3; `engines/vibration-raman.md` § 3, § 3.2: the
    modes computed the Raman step's rule could not take -- under
    ``zero_point_fraction`` an imaginary mode, which has no zero-point
    amplitude and takes the force-constant displacement; under
    ``force_constant_step`` none -- a mode computed being one none of whose
    sides is *left out*, *failed* or *not run*, computed or computing while
    its run goes, as its run's calls say them (the person, 2026-12-19: a
    mode with either side left out reads *left out* everywhere) -- read from
    a result's optical citation (both modes planned), its modes and each
    call's state as the run's calls answer it
    (`vibration.modes_the_step_could_not_take`, `results.modes_computed`),
    the list the run's Methods sentence and the Raman view name.  THE
    SILENT FAILURE: a Methods paragraph or a view saying every mode was
    pushed by half its zero-point amplitude while the imaginary one took
    the force constants' displacement -- or naming one never pushed, or
    one a stop left with a side failed or never run."""
    from molbuilder.spectra.results import ModeData, modes_computed
    rule, fraction, (plus, minus), expected = _STEP_NOT_TAKEN[row]
    modes = [ModeData(index_1based=k, frequency_cm1=m.frequency_cm1,
                      raman_activity_a4_amu=None, ir_intensity_km_mol=None,
                      eigenvector_canonical=m.eigenvector_canonical_per_amu12,
                      eigenvector_display=m.eigenvector_canonical_per_amu12,
                      has_imag=m.has_imag)
             for k, m in ((1, _imaginary_h2()), (2, h2_mode()))]
    optical = {"step": {"rule": rule, "zero_point_fraction": fraction},
               "displacement_ang": DELTA_FC_ANG,
               "modes": [{"mode": k, "frequency_cm1": m.frequency_cm1,
                          "dq_amu12_ang": DELTA_FC_ANG}
                         for k, m in ((1, _imaginary_h2()), (2, h2_mode()))]}
    states = {(None, 0): "done", (1, +1): plus, (1, -1): minus,
              (2, +1): "done", (2, -1): "done"}
    assert V.modes_the_step_could_not_take(
        optical, modes, modes_computed(optical, states)) == expected


# --------------------------------------------------------------------- #
#  The imaginary flag, and a derivative projected onto a mode            #
#  (`engines/vibration-record.md` § 2)                                   #
# --------------------------------------------------------------------- #

#: A mass-weighted Hessian eigenvalue in Eh/(bohr^2 amu) -- 2e-5 is about
#: 23 cm-1 -- and whether its mode is imaginary: the science's sign,
#: omega^2 = lambda, a negative curvature an unstable mode.
@pytest.mark.parametrize("eigenvalue, imaginary", [
    (-2.0e-5, True),       # a saddle's mode
    (0.0, False),          # no curvature, no instability
    (2.0e-5, False)],      # a minimum's mode
    ids=["negative", "zero", "positive"])
def test_a_mode_is_imaginary_where_its_curvature_is_negative(eigenvalue,
                                                             imaginary):
    """`engines/vibration-record.md` § 2: a mode is imaginary where its wavenumber is negative,
    the sign every route carries it in from the mass-weighted Hessian's
    eigenvalue -- the road's own conversion here (`frequencies_cm1`), as
    both engines take it.  THE SILENT FAILURE: an engine's flag read
    otherwise than its sign -- a saddle's mode taken as real, its zero-point
    amplitude and thermal row stated, a zero curvature called unstable --
    each engine's `has_imag` and a probe's view disagreeing for one mode."""
    nu, = frequencies_cm1(np.array([eigenvalue]))
    assert V.is_imaginary(nu) is imaginary


def _stretch(m_a: float, m_b: float, e: np.ndarray):
    """A diatomic's stretch along ``e``, canonical (``sum m |L|^2 = 1``):
    ``L_a = -sqrt(mu)/m_a e``, ``L_b = sqrt(mu)/m_b e`` -- the bond lengthens
    by ``1/sqrt(mu)`` per unit ``Q`` -- and its reduced mass ``mu``."""
    mu = m_a * m_b / (m_a + m_b)
    return np.array([-math.sqrt(mu) / m_a * e, math.sqrt(mu) / m_b * e]), mu


#: CO's stretch along no axis, and three quantities whose change with each
#: atom's x, y, z is known on paper -- a number, a vector, a tensor per
#: coordinate: ``(derivative over (atom, xyz, ...), its change along the
#: mode)``, each a function of the bond direction ``e`` and ``mu``.
_E = np.array([1.0, 2.0, 2.0]) / 3.0
_KAPPA, _Q, _ALPHA1, _ALPHA0, _R = 0.3, 0.45, 2.5, 1.7, 1.128


def _bond_polarizability(sign: int) -> np.ndarray:
    """``d(alpha_ij)/d(R_a)`` of a bond's polarizability written whole,
    ``alpha(r) e_i e_j`` with ``alpha(r0) != 0``, for the atom at the bond's
    end ``sign`` (-1 its start, +1 its end): ``alpha' e_a e_i e_j`` from its
    length and ``(alpha/r)(P_ia e_j + e_i P_ja)`` from its turn, ``P = I - e
    e^T`` -- the turn, which a stretch does not feel, makes the derivative
    other than symmetric between the coordinate's axis and the quantity's."""
    turn = np.eye(3) - np.outer(_E, _E)
    return sign * (_ALPHA1 * np.einsum("a,i,j->aij", _E, _E, _E)
                   + (_ALPHA0 / _R) * (np.einsum("ia,j->aij", turn, _E)
                                       + np.einsum("i,ja->aij", _E, turn)))

_PROJECTIONS = {
    # the charge on O, flowing with the bond's length r: q = q0 + kappa r
    "a charge flowing with the bond's length": (
        np.array([-_KAPPA * _E, _KAPPA * _E]),
        lambda mu: _KAPPA / math.sqrt(mu)),
    # +q on C and -q on O, fixed: d(mu_i)/d(R_k,a) = q_k delta_ai
    "a point-charge pair's dipole": (
        np.array([_Q * np.eye(3), -_Q * np.eye(3)]),
        lambda mu: -(_Q / math.sqrt(mu)) * _E),
    # a bond's polarizability written whole, alpha(r) e e^T: along the
    # stretch only its length changes, alpha' per unit length
    "a bond's polarizability": (
        np.array([_bond_polarizability(-1), _bond_polarizability(+1)]),
        lambda mu: (_ALPHA1 / math.sqrt(mu)) * np.outer(_E, _E)),
}


@pytest.mark.parametrize("case", list(_PROJECTIONS))
def test_a_derivatives_change_along_a_mode_is_its_projection(case):
    """`engines/vibration-record.md` § 2: ``dX/dQ = sum_k (dX/dR_k) . L_k`` over the canonical
    rows -- on CO's stretch along no axis, against the closed form on paper,
    ``kappa/sqrt(mu)``, ``-(q/sqrt(mu)) e``, ``(alpha'/sqrt(mu)) e e^T`` --
    the bond's polarizability whole, its turn in the derivative and none
    along the stretch.
    THE SILENT FAILURE: the infrared or the Raman of every mode projected
    otherwise -- an axis of the derivative summed in place of an atom's
    coordinate, the rows of one atom paired with another's -- every
    strength wrong with its spectrum's shape intact."""
    derivative, expected = _PROJECTIONS[case]
    rows, mu = _stretch(12.000, 15.995, _E)
    assert np.einsum("a,ai,ai->", np.array([12.000, 15.995]), rows, rows) \
        == pytest.approx(1.0, rel=1e-12)
    got = V.projected_on_mode(derivative, rows)
    assert np.asarray(got) == pytest.approx(expected(mu), rel=1e-12,
                                            abs=1e-15)


# --------------------------------------------------------------------- #
#  The states (§ 2b.3)                                                   #
# --------------------------------------------------------------------- #

@pytest.mark.parametrize("n, beyond", [(0, 0.157), (1, 0.112), (2, 0.095),
                                       (5, None)])
def test_n_quanta_exactly_is_the_oscillators_own_density(n, beyond):
    """§ 2b.3: ``P_n`` integrates to 1, its ``<Q^2> = (2n+1) Q_zp^2`` and
    ``<Q^4> = 3 (2n^2+2n+1) Q_zp^4``, it has ``n`` zeros, and its weight
    beyond the classical turning points ``±Q_zp sqrt(2(2n+1))`` is the
    chapter's: 15.7 %, 11.2 %, 9.5 % for 0, 1, 2 quanta."""
    q = q_zp_codata(4400.0)
    s = h2_mode().bind(states.level(n)).distribution
    reach = q * (math.sqrt(2 * (2 * n + 1)) + 10)
    norm = integrate.quad(s.pdf, -reach, reach, limit=400)[0]
    q2 = integrate.quad(lambda x: x * x * s.pdf(x), -reach, reach,
                        limit=400)[0]
    q4 = integrate.quad(lambda x: x ** 4 * s.pdf(x), -reach, reach,
                        limit=400)[0]
    assert norm == pytest.approx(1.0, abs=1e-10)
    assert q2 == pytest.approx((2 * n + 1) * q * q, rel=1e-8)
    assert q4 == pytest.approx(3 * (2 * n * n + 2 * n + 1) * q ** 4, rel=1e-8)
    assert s.moment(2) == pytest.approx(q2, rel=1e-10)
    assert s.moment(4) == pytest.approx(q4, rel=1e-10)
    turning = q * math.sqrt(2 * (2 * n + 1))
    grid = np.linspace(-turning, turning, 20001)
    p = s.pdf(grid)
    minima = [i for i in range(1, len(p) - 1)
              if p[i] <= p[i - 1] and p[i] <= p[i + 1] and p[i] < 1e-6 * p.max()]
    assert len(minima) == n
    if beyond is not None:
        assert 1.0 - (s.cdf(turning) - s.cdf(-turning)) == pytest.approx(
            beyond, abs=5e-4)


def test_n_quanta_beyond_its_rules_reach_from_zero_keeps_its_own_rule():
    """§ 2b.3, § 2b.4: a dozen quanta -- more than any rule's nodes reach
    from the ground state, so its rule is taken on the states ``|n>``
    reaches alone -- answers its moments ``<Q^2> = (2n+1) Q_zp^2`` and
    ``<Q^4> = 3 (2n^2+2n+1) Q_zp^4``, and each rule's frames reproduce them
    to its degree.  The silent failure: a rule taken on the wrong states,
    its frames another state's."""
    n = 12
    q = q_zp_codata(4400.0)
    bound = h2_mode().bind(states.level(n))
    s = bound.distribution
    # 1e-8: molbuilder's constants against CODATA's, as the density's row.
    assert s.moment(2) == pytest.approx((2 * n + 1) * q * q, rel=1e-8)
    assert s.moment(4) == pytest.approx(3 * (2 * n * n + 2 * n + 1) * q ** 4,
                                        rel=1e-8)
    for m in (3, 5, 7):
        f = bound.frames(m)
        x, w = f.q_amu12_ang[:, 0], f.weights
        for k in range(0, 2 * m):
            assert float(np.sum(w * x ** k)) == pytest.approx(
                s.moment(k), rel=1e-9, abs=1e-12 * q ** k), (m, k)


def test_thermal_is_mehlers_sum_of_the_number_states():
    """§ 2b.3: the ``p_n``-weighted sum of the ``P_n`` is the Gaussian of
    ``sigma^2 = (2 nbar + 1) Q_zp^2``, ``p_n = nbar^n / (nbar+1)^(n+1)``."""
    mode, nbar = h2_mode(), 0.7
    thermal = mode.bind(states.thermal(mean_quanta=nbar)).distribution
    q = mode.zero_point_amplitude_amu12_ang
    xs = np.linspace(-4 * q, 4 * q, 17)
    mix = sum(nbar ** n / (nbar + 1) ** (n + 1)
              * mode.bind(states.level(n)).distribution.pdf(xs)
              for n in range(120))
    sigma = q * math.sqrt(2 * nbar + 1)
    gauss = np.exp(-0.5 * (xs / sigma) ** 2) / (math.sqrt(2 * math.pi) * sigma)
    assert mix == pytest.approx(gauss, rel=1e-10, abs=1e-12)
    assert thermal.pdf(xs) == pytest.approx(gauss, rel=1e-12)


@pytest.mark.parametrize("temperature_k", [0.0, 77.0, 298.15, 3000.0])
def test_a_temperatures_quanta_are_bose_and_einsteins(temperature_k):
    """§ 2a: ``nbar = 1 / (exp(h c nu / k_B T) - 1)``, 0 at 0 K, and the
    spread ``Q_zp sqrt(2 nbar + 1)`` -- ``Q_zp`` at 0 K."""
    nu = 700.0
    expected = (0.0 if temperature_k == 0 else 1.0 / math.expm1(
        codata.h * codata.c * nu * 100 / (codata.k * temperature_k)))
    s = h2_mode(nu).bind(states.thermal(temperature_k=temperature_k))
    assert s.mean_quanta == pytest.approx(expected, rel=1e-8, abs=1e-15)
    assert s.spread_amu12_ang == pytest.approx(
        q_zp_codata(nu) * math.sqrt(2 * expected + 1), rel=1e-7)


def test_hot_the_thermal_spread_is_the_classical_one():
    """§ 2b.3: ``sigma^2 -> k_B T / omega^2`` hot -- the classical state's."""
    nu, t = 10.0, 1.0e5                              # h c nu / k T ~ 1e-4
    mode = h2_mode(nu)
    classical = mode.bind(states.classical_thermal(temperature_k=t)
                          ).distribution
    assert classical.moment(2) == pytest.approx(
        codata.k * t / omega_si(nu) ** 2 / AMU_KG * 1e20, rel=1e-7)
    assert mode.bind(states.thermal(temperature_k=t)).distribution.moment(2) \
        / classical.moment(2) == pytest.approx(1.0, abs=1e-8)


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


Q_ZP_4400 = q_zp_codata(4400.0)
SIGMA_THERMAL = Q_ZP_4400 * math.sqrt(2 * 0.7 + 1)          # 0.7 mean quanta
SIGMA_CLASSICAL = math.sqrt(codata.k * 3000.0 / omega_si(4400.0) ** 2
                            / AMU_KG) * 1e10                # 3000 K


@pytest.mark.parametrize("chain, x, expected", [
    (states.thermal(mean_quanta=0.7), SIGMA_THERMAL, _normal_cdf(1.0)),
    (states.thermal(mean_quanta=0.7), -2 * SIGMA_THERMAL, _normal_cdf(-2.0)),
    (states.classical_thermal(temperature_k=3000.0), SIGMA_CLASSICAL,
     _normal_cdf(1.0)),
    (states.classical_thermal(temperature_k=0.0), 0.0, 1.0),
    (states.classical_thermal(temperature_k=0.0), -1.0e-6, 0.0),
], ids=["thermal at one spread", "thermal two spreads below",
        "classical at one spread", "classical at 0 K, at rest",
        "classical at 0 K, below rest"])
def test_each_states_distribution_is_its_closed_form(chain, x, expected):
    """§ 2b.3: the chance that ``Q`` is ``x`` or less -- the Gaussian's
    ``(1 + erf(x / sqrt(2) sigma)) / 2``; all of it at rest for a classical
    mode at 0 K -- by the generic tools alone (`engines/vibration-frames.md`
    § 9.1): the chain placed on the oscillator, its distribution in ``x``
    put in ``Q`` by the zero-point amplitude.  THE SILENT FAILURE: a
    classical mode given the zero-point amplitude."""
    s = dist.of_state(chain.on(Oscillator(4400.0))).scaled(Q_ZP_4400)
    assert s.cdf(x) == pytest.approx(expected, rel=1e-7, abs=1e-12)


def test_a_classical_mode_at_rest_sits_at_zero():
    """§ 2b.3: classically, at 0 K, the molecule is at rest at ``Q = 0`` --
    all of it there: a point, its density infinite at 0 and nothing
    elsewhere, no spread, every frame at 0."""
    s = h2_mode().bind(states.classical_thermal(temperature_k=0.0))
    assert list(s.distribution.pdf(np.array([0.0, 1.0e-3, -1.0e-3]))) == [
        math.inf, 0.0, 0.0]
    assert s.spread_amu12_ang == 0.0
    assert set(s.frames(3).q_amu12_ang[:, 0]) == {0.0}


# --------------------------------------------------------------------- #
#  The frames (§ 2b.4)                                                   #
# --------------------------------------------------------------------- #

def _moment_of(frames, k):
    return sum(w * x ** k for x, w in zip(frames.q_amu12_ang[:, 0],
                                          frames.weights))


@pytest.mark.parametrize("nodes", [3, 5, 7])
def test_a_gaussian_states_frames_are_exact_to_their_degree(nodes):
    """§ 2b.4, § 5.1: the Gauss–Hermite rule of ``m`` frames reproduces the
    Gaussian's moments ``sigma^k (k-1)!!`` to degree ``2m - 1``; three
    frames sit at ``0`` and ``±sqrt(3) sigma``, weights 2/3 and 1/6."""
    s = h2_mode().bind(states.thermal(temperature_k=298.15))
    sigma = s.spread_amu12_ang
    f = s.frames(nodes)
    assert sum(f.weights) == pytest.approx(1.0)
    assert f.exact_to_degree == 2 * nodes - 1
    for k in range(0, 2 * nodes):
        exact = 0.0 if k % 2 else sigma ** k * math.prod(range(k - 1, 0, -2))
        assert _moment_of(f, k) == pytest.approx(exact, rel=1e-10,
                                                 abs=1e-14 * sigma ** k)
    if nodes == 3:
        assert sorted(f.q_amu12_ang[:, 0]) == pytest.approx(
            [-math.sqrt(3) * sigma, 0.0, math.sqrt(3) * sigma], abs=1e-15)
        assert sorted(f.weights) == pytest.approx([1 / 6, 1 / 6, 2 / 3])


@pytest.mark.parametrize("n, nodes", [(1, 3), (2, 3), (2, 5), (4, 4)])
def test_n_quantas_frames_are_the_gauss_rule_of_its_own_density(n, nodes):
    """§ 2b.4: the Gauss rule whose weight function is ``P_n`` -- exact for
    its moments to degree ``2m - 1``, each moment integrated here from the
    closed form, ``P_n = H_n(xi)^2 e^{-xi^2} / (2^n n! sqrt(2 pi) Q_zp)``."""
    s = h2_mode().bind(states.level(n))
    f = s.frames(nodes)
    assert f.exact_to_degree == 2 * nodes - 1
    q_zp = s.mode.zero_point_amplitude_amu12_ang
    reach = q_zp * (math.sqrt(2 * (2 * n + 1)) + 10)

    def density(x):
        xi = x / (math.sqrt(2) * q_zp)
        return (special.eval_hermite(n, xi) ** 2 * math.exp(-xi * xi)
                / (2 ** n * math.factorial(n) * math.sqrt(2 * math.pi) * q_zp))
    for k in range(0, 2 * nodes):
        exact = integrate.quad(lambda x: x ** k * density(x), -reach, reach,
                               limit=400)[0]
        assert _moment_of(f, k) == pytest.approx(
            exact, rel=1e-8, abs=1e-12 * reach ** k)


# --------------------------------------------------------------------- #
#  A chain or a distribution bound to a mode -- every temperature        #
#  explicit (`engines/vibration-frames.md` § 2;                         #
#  `engines/vibration-record.md` § 9, item 6)                           #
# --------------------------------------------------------------------- #

def _imaginary_h2() -> V.Mode:
    """H2's stretch as an imaginary mode -- a negative frequency, as the
    result's reader states one: no harmonic state."""
    return mode_of(index_1based=1, frequency_cm1=-120.0, has_imag=True,
                   eigenvector_canonical_per_amu12=(
                       h2_mode().eigenvector_canonical_per_amu12),
                   free_atom_idxs=(0, 1), masses_amu=h2_mode().masses_amu,
                   element_symbols=("H", "H"),
                   positions_ang=h2_mode().positions_ang)


def _zero_h2() -> V.Mode:
    """H2's stretch at 0 cm-1 -- no curvature: not imaginary
    (`engines/vibration-record.md` § 2), and no harmonic state."""
    return replace(_imaginary_h2(), frequency_cm1=0.0, has_imag=False)


def _n_codata(nu_cm1: float, temperature_k: float) -> float:
    """Bose and Einstein's ``1 / (exp(h c nu / k_B T) - 1)``, from CODATA."""
    return 1.0 / math.expm1(codata.h * codata.c * nu_cm1 * 100.0
                            / (codata.k * temperature_k))


#: A PERSON'S OWN LIST, levels 0, 1, 2 at 1/4, 1/2, 1/4: <x^2> = sum_n p_n
#: (2n + 1) = 3 (science § 2b.3).
_PERSONS_LIST = dist.LevelList([0.25, 0.5, 0.25])

#: THE BINDING'S TABLE (`engines/vibration-frames.md` § 2): a mode of ``nu``
#: whose record states ``record_k``, the chain or distribution bound to it,
#: and what the mode's state answers -- its start's temperature and where it
#: came from, its words, its mean quanta and spread by the science's closed
#: forms on CODATA's constants (science § 2b.3, § 2e.1: a thermal state's
#: ``nbar``, one quantum added ``2 nbar + 1``; every quantum state's spread
#: ``Q_zp sqrt(2 <n> + 1)``; the classical one's ``sqrt(k_B T) / omega``).
_BINDINGS = {
    "an open start takes the record's": (
        200.0, 300.0, states.thermal().add_quantum(),
        dict(temperature=(300.0, "the record's"),
             words="thermal at 300 K (0.621 mean quanta), the record's "
                   "temperature; one quantum added",
             mean=lambda: 2.0 * _n_codata(200.0, 300.0) + 1.0)),
    "a chain naming its own temperature": (
        200.0, 500.0, states.thermal(temperature_k=300.0).add_quantum(),
        dict(temperature=(300.0, "given"),
             words="thermal at 300 K (0.621 mean quanta); one quantum added",
             mean=lambda: 2.0 * _n_codata(200.0, 300.0) + 1.0)),
    "the classical bell curve, open": (
        700.0, 500.0, states.classical_thermal(),
        dict(temperature=(500.0, "the record's"),
             words="the classical bell curve at 500 K, the record's "
                   "temperature, no zero-point motion",
             mean=lambda: None,
             spread=lambda: math.sqrt(codata.k * 500.0 / AMU_KG)
             / omega_si(700.0) * 1e10)),
    "a start of no temperature": (
        700.0, 500.0, states.level(2),
        dict(temperature=(None, None), words="2 quanta exactly",
             mean=lambda: 2.0)),
    "a distribution given": (
        700.0, 500.0, _PERSONS_LIST,
        dict(temperature=(None, None), words="a list over 3 levels, 1 mean quantum",
             mean=lambda: None,
             spread=lambda: q_zp_codata(700.0) * math.sqrt(3.0))),
}


@pytest.mark.parametrize("case", list(_BINDINGS))
def test_a_chain_or_a_distribution_bound_to_a_mode(case):
    """`engines/vibration-frames.md` § 2 (the user's rule, `engines/vibration-record.md`
    § 9, item 6): a chain is placed on the mode's oscillator -- an open start taking
    the vibration record's temperature, said in ``temperature_from`` and
    after its start in the words (*thermal at 300 K (0.621 mean quanta), the
    record's temperature; one quantum added*), a chain naming its own
    temperature ``given``, a start of none (a level) taking none -- and a
    distribution of ``x`` given is taken as it is, no chain and no state,
    its own words said as the person's; each its mean quanta and spread by
    the closed forms.  THE SILENT FAILURES: a state drawn at a temperature
    no one named, unsaid; a distribution given read as a chain of no
    temperature."""
    nu, record_k, given, want = _BINDINGS[case]
    d = h2_mode(nu, temperature_k=record_k).bind(given)
    assert (d.temperature_k, d.temperature_from) == want["temperature"]
    mean = want["mean"]()
    if isinstance(given, states.Chain):
        assert d.chain is given and d.state is not None
        assert d.words == want["words"], d.words
    else:
        assert (d.chain, d.state) == (None, None)
        # ITS OWN WORDS, said as the person's (§ 2's `words` row).
        assert d.words.startswith(want["words"]) and \
            "the person's own" in d.words, d.words
    if mean is None:
        assert d.mean_quanta is None
    else:
        assert d.mean_quanta == pytest.approx(mean, rel=1e-6)
    spread = (want["spread"]() if "spread" in want
              else q_zp_codata(nu) * math.sqrt(2.0 * mean + 1.0))
    assert d.spread_amu12_ang == pytest.approx(spread, rel=1e-6)


@pytest.mark.parametrize("make, refused", [
    (lambda: h2_mode(700.0).bind(states.thermal()),
     "name a temperature: the record states none"),
    (lambda: h2_mode(700.0).bind(states.classical_thermal()),
     "name a temperature: the record states none"),
    (lambda: _imaginary_h2().bind(states.thermal(temperature_k=300.0)),
     r"mode 1, at -120 cm⁻¹, has no positive frequency \(imaginary, or "
     r"zero\): it has no harmonic state"),
    (lambda: _zero_h2().bind(states.thermal(temperature_k=300.0)),
     r"mode 1, at 0 cm⁻¹, has no positive frequency \(imaginary, or "
     r"zero\): it has no harmonic state"),
    (lambda: h2_mode().bind(states.thermal(temperature_k=300.0).on(
        Oscillator(4400.0))), "a mode is bound to a chain"),
    (lambda: h2_mode().bind("300 K"), "a mode is bound to a chain"),
    (lambda: V.probe_rule(700.0, {"chain": states.thermal().to_record(),
                                  "temperature_k": None,
                                  "temperature_from": "given"}, 3),
     "name a temperature: the state's record states none"),
], ids=["an open start, a record of none", "an open classical start, a "
        "record of none", "an imaginary mode", "a mode at 0 cm-1",
        "a chain already placed", "words",
        "a probe's state written open, of no temperature"])
def test_a_binding_that_is_none_is_refused_by_name(make, refused):
    """`engines/vibration-frames.md` § 2: refused by name -- an open start
    on a record stating no temperature (*name a temperature: the record
    states none*; a state's own record written open with none, a probe's,
    *the state's record states none*), a mode of no positive frequency -- an imaginary one, or
    one at 0 cm-1, which is no imaginary mode (`engines/vibration-record.md`
    § 2) -- which has no oscillator, named at its frequency, and
    anything but a chain or a distribution -- a chain already placed on
    another oscillator among them.  THE SILENT FAILURES: a state at a
    temperature from nowhere; an imaginary mode drawn as if it had a
    harmonic width; a mode at 0 cm-1 called imaginary; a state placed on
    another frequency taken for this mode's; a mode refused with no word of
    its frequency, which 2.94.1's frame-set door named."""
    with pytest.raises(ValueError, match=refused):
        make()


def _double_factorial(k: int) -> int:
    return math.prod(range(k - 1, 0, -2))


#: EACH MODE'S STATE'S AVERAGES IN ``x = Q / Q_zp``, by the science's closed
#: forms (science § 2b.3, § 2e.1, § 2e.3; `engines/vibration-frames.md`
#: § 9.1's families), 0 for an odd ``k``: a thermal state of ``nbar`` the
#: bell curve, ``(k-1)!! (2 nbar + 1)^(k/2)`` -- ``<x^2> = 2 nbar + 1``; one
#: quantum added to it, with ``s = 2 nbar + 1``, ``s^(k/2) (k-1)!! (nbar/s +
#: (nbar + 1)(k + 1)/s)`` -- ``<x^2> = 4 nbar + 3``, ``<x^4> = 3 s (6 nbar +
#: 5)``, 7 and 99 at ``nbar = 1`` (science § 2e.3's worked chain).
_IN_X = {
    "thermal at 300 K": (
        states.thermal(temperature_k=300.0),
        lambda nbar, k: (0.0 if k % 2 else _double_factorial(k)
                         * (2.0 * nbar + 1.0) ** (k // 2))),
    "one photon on a warm mode": (
        states.thermal(temperature_k=300.0).add_quantum(),
        lambda nbar, k: (0.0 if k % 2 else (2.0 * nbar + 1.0) ** (k // 2)
                         * _double_factorial(k)
                         * (nbar + (nbar + 1.0) * (k + 1))
                         / (2.0 * nbar + 1.0))),
}


@pytest.mark.parametrize("case", list(_IN_X))
def test_the_bound_distribution_is_the_generic_one_in_q(case):
    """`engines/vibration-frames.md` § 2: binding puts the state's
    distribution of ``x`` in the mode's unit, ``Q = Q_zp x`` -- its averages
    ``<Q^k> = Q_zp^k <x^k>`` the science's closed forms (a warm 120 cm-1
    mode at 300 K, ``nbar`` and ``Q_zp`` by CODATA), and its own frames
    exact to degree ``2m - 1`` against them (science § 2b.4).  THE SILENT
    FAILURES: a state left in ``x`` or scaled twice, every frame off by
    ``Q_zp``; one photon on a warm mode averaged as the thermal state of
    its mean."""
    chain, in_x = _IN_X[case]
    d = _model_vibration().mode(1).bind(chain)
    nbar, q_zp = _n_codata(120.0, 300.0), q_zp_codata(120.0)
    for k in range(10):
        assert d.distribution.moment(k) == pytest.approx(
            q_zp ** k * in_x(nbar, k), rel=1e-6, abs=1e-300), k
    assert d.spread_amu12_ang == pytest.approx(
        q_zp * math.sqrt(in_x(nbar, 2)), rel=1e-6)
    for m in (3, 5):
        f = d.frames(m)
        assert f.exact_to_degree == 2 * m - 1
        for k in range(2 * m):
            assert _moment_of(f, k) == pytest.approx(
                q_zp ** k * in_x(nbar, k), rel=1e-6,
                abs=1e-12 * q_zp ** k), (m, k)


def test_an_imaginary_mode_has_moves_and_no_harmonic_width():
    """§ 2b.1: an imaginary mode has no zero-point amplitude -- a coordinate
    given still moves its atoms; a count of zero-point amplitudes of it is
    refused (`test_a_coordinate_a_mode_cannot_take_is_refused_by_name`; its
    binding, `test_a_binding_that_is_none_is_refused_by_name`)."""
    mode = _imaginary_h2()
    assert mode.zero_point_amplitude_amu12_ang is None
    assert mode.coordinate(mode.displacement(0.05)) == pytest.approx(0.05)


#: A row per coordinate a mode's moves cannot take (§ 2b.2): the mode, what
#: is given, and the words its two doors refuse it in.
_COORDINATES_REFUSED = {
    "neither the coordinate nor a count of zero-point amplitudes": (
        h2_mode, {},
        "give the coordinate q (amu½·Å) or zero_point_amplitudes, one of "
        "the two"),
    "both the coordinate and a count of zero-point amplitudes": (
        h2_mode, {"q": 0.05, "zero_point_amplitudes": 1.0},
        "give the coordinate q (amu½·Å) or zero_point_amplitudes, one of "
        "the two"),
    "a count of zero-point amplitudes of an imaginary mode": (
        _imaginary_h2, {"zero_point_amplitudes": 1.0},
        "mode 1, at -120 cm⁻¹, has no positive frequency (imaginary, or "
        "zero): it has no zero-point amplitude"),
    "a count of zero-point amplitudes of a mode at 0 cm-1": (
        _zero_h2, {"zero_point_amplitudes": 1.0},
        "mode 1, at 0 cm⁻¹, has no positive frequency (imaginary, or "
        "zero): it has no zero-point amplitude"),
    "a coordinate in words": (
        h2_mode, {"q": "0.1"},
        "the coordinate q is a number, in amu½·Å; got '0.1'"),
    "a truth value for the coordinate": (
        h2_mode, {"q": True},
        "the coordinate q is a number, in amu½·Å; got True"),
    "a coordinate of NaN": (
        h2_mode, {"q": float("nan")},
        "the coordinate q is a number, in amu½·Å; got nan"),
    "a truth value for a count of zero-point amplitudes": (
        h2_mode, {"zero_point_amplitudes": True},
        "zero_point_amplitudes is a number, a count of the mode's zero-point "
        "amplitude; got True"),
}


@pytest.mark.parametrize("door", ["displacement", "displaced"])
@pytest.mark.parametrize("row", list(_COORDINATES_REFUSED))
def test_a_coordinate_a_mode_cannot_take_is_refused_by_name(row, door):
    """§ 2b.2: a mode's atom moves (`Mode.displacement`) and its displaced
    geometry (`Mode.displaced`) take the coordinate ``q`` or a count of
    zero-point amplitudes, one of the two, a number (`model/datafiles.md`
    § 2c) -- neither or both refused naming the
    two, a value that is no number -- a text, a truth value, NaN -- naming
    it, and a count of a mode's that has none -- an imaginary one, or one at
    0 cm-1 -- naming the mode.  THE SILENT FAILURES: a refusal naming a
    keyword the call no longer takes; ``True`` read as 1, ``"0.1"`` as
    0.1, NaN as a geometry of NaN."""
    make, given, words = _COORDINATES_REFUSED[row]
    with pytest.raises(ValueError) as refused:
        getattr(make(), door)(**given)
    assert str(refused.value) == words


def test_a_frames_geometries_are_each_atom_at_r_plus_q_l():
    """§ 2b.2, § 2b.4: each frame of a state is every atom at ``R + Q_j L``,
    its weight the rule's."""
    mode = h2_mode()
    got = mode.bind(states.thermal(temperature_k=298.15)).frames(3)
    for q, geometry in zip(got.q_amu12_ang[:, 0], got.positions_ang):
        assert geometry == pytest.approx(
            mode.positions_ang
            + q * mode.eigenvector_canonical_over_atoms_per_amu12, abs=1e-15)
    assert sum(got.weights) == pytest.approx(1.0)


def test_a_thousand_quanta_keep_the_oscillators_moments():
    """§ 2b.3 at a large ``n``: ``<Q^2> = (2n+1) Q_zp^2``, ``<Q^4> =
    3 (2n^2+2n+1) Q_zp^4``, half the weight below 0, a finite density, and
    frames that hold the spread -- no number overflows on the way."""
    n = 1000
    bound = h2_mode().bind(states.level(n))
    s = bound.distribution
    q = bound.mode.zero_point_amplitude_amu12_ang
    assert s.moment(2) == pytest.approx((2 * n + 1) * q * q, rel=1e-12)
    assert s.moment(4) == pytest.approx(3 * (2 * n * n + 2 * n + 1) * q ** 4,
                                        rel=1e-12)
    assert s.cdf(0.0) == pytest.approx(0.5, abs=1e-9)
    assert math.isfinite(s.pdf(3.0 * q))
    f = bound.frames(5)
    assert sum(f.weights) == pytest.approx(1.0)
    assert _moment_of(f, 2) == pytest.approx((2 * n + 1) * q * q, rel=1e-10)


def test_a_held_atom_stays_still_and_adds_nothing_to_its_elements_share():
    """§ 2b.2, `engines/vibration-record.md` § 3, `engines/vibration.md` § 6.3: a mode over two free hydrogens beside a
    held gold -- the record's rows the free atoms', its zero-point field
    ``Q_zp`` times them; every answer over every atom keeps the gold where
    it is: its r.m.s. move 0 and each hydrogen's ``sigma |L_H|``, every frame
    and displaced geometry the gold at ``R_Au`` and each hydrogen at
    ``R_H + Q L_H``; the shares over the free atoms alone, the gold none."""
    a = 1.0 / math.sqrt(2.0 * M_H)
    rows = np.array([[0.0, 0.0, a], [0.0, 0.0, -a]])
    at = np.array([[0.0, 0.0, -2.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.741]])
    mode = mode_of(index_1based=1, frequency_cm1=4400.0, has_imag=False,
                   eigenvector_canonical_per_amu12=rows, free_atom_idxs=(1, 2),
                   masses_amu=np.array([196.97, M_H, M_H]),
                   element_symbols=("Au", "H", "H"), positions_ang=at)
    q_zp = q_zp_codata(4400.0)
    assert mode.motion_shares(by="element") == pytest.approx({"H": 1.0})
    assert mode.zero_point_displacement_ang == pytest.approx(q_zp * rows,
                                                             rel=1e-7)
    cold = mode.bind(states.thermal(temperature_k=0.0))
    assert cold.atom_rms_ang == pytest.approx([0.0, q_zp * a, q_zp * a],
                                              rel=1e-7)
    frames = cold.frames(3)
    for q, geometry in zip(list(frames.q_amu12_ang[:, 0]) + [0.05],
                           list(frames.positions_ang) + [mode.displaced(0.05)]):
        assert geometry == pytest.approx(
            np.array([at[0], at[1] + q * rows[0], at[2] + q * rows[1]]),
            abs=1e-15)


# --------------------------------------------------------------------- #
#  The draws, frames for other states, the molecule's motion and its     #
#  snapshots (`engines/vibration-frames.md` § 2-§ 4, § 7, § 8)          #
# --------------------------------------------------------------------- #

def _model_vibration(record_temperature_k=300.0) -> V.Vibration:
    """The model molecule (`support.model_vibration`, the one builder): the
    closed forms of science § 2b.5 and § 2c hold for any such set."""
    from support.model_vibration import model_vibration
    return model_vibration(record_temperature_k)


#: EVERY MODE THERMAL AT 300 K -- the motions' background below, a chain
#: naming its own temperature (`engines/vibration-frames.md` § 3.1).
_WARM = states.thermal(temperature_k=300.0)


@pytest.mark.parametrize("chain", [
    states.thermal(temperature_k=300.0), states.level(3),
    states.classical_thermal(temperature_k=600.0),
    states.thermal(temperature_k=1000.0).add_quantum(),
], ids=["thermal", "3 quanta", "classical", "one photon on a warm mode"])
def test_each_states_draws_follow_its_own_distribution(chain):
    """§ 2c.3, `engines/vibration-frames.md` § 2: a mode's state's draws
    follow its distribution (a two-sided Kolmogorov test against its
    ``cdf``), one standard normal number ``z`` per draw from the mode's own
    stream ``(seed, mode, 0)`` -- each the ``Q`` where the distribution
    reaches ``Phi(z)`` (science § 2d.5), numpy's generator seeded with that
    key giving the ``z``.  THE SILENT FAILURES: a state drawn from another's
    distribution, a bell curve for n quanta, which no average of a few
    frames would show; draws from another mode's stream, which a
    Kolmogorov test passes."""
    from scipy import stats
    s = _model_vibration().mode(2).bind(chain)
    x = s.draw(4000, seed=12)
    assert stats.kstest(x, s.distribution.cdf).pvalue > 1e-3
    z = np.random.default_rng([12, 2, 0]).standard_normal(4000)
    assert s.distribution.cdf(x) == pytest.approx(stats.norm.cdf(z),
                                                  abs=1e-9)


def test_a_draw_continues_its_seed_from_the_modes_own_stream():
    """`engines/vibration-frames.md` § 2, § 3.3: draws ``start ...`` of a
    seed's sequence are the same however many were asked; each mode draws
    from its own streams, keyed by its number; the seed is required.  THE
    SILENT FAILURE: a set made larger later drawing other frames than its
    first part."""
    v = _model_vibration()
    s = v.mode(2).bind(states.level(1))
    whole = s.draw(16, seed=5)
    assert np.array_equal(s.draw(8, seed=5), whole[:8])
    assert np.array_equal(s.draw(8, seed=5, start=8), whole[8:])
    assert not np.array_equal(v.mode(3).bind(states.level(1)).draw(
        16, seed=5), whole)
    with pytest.raises(ValueError, match="seed"):
        s.draw(4, seed=None)


@pytest.mark.parametrize("chain, nodes", [
    (states.thermal(temperature_k=300.0), 3),
    (states.thermal(temperature_k=300.0), 5),
    (states.level(2), 5), (states.level(3), 7),
    (states.thermal(temperature_k=300.0), 4), (states.level(1), 4),
    (states.thermal(temperature_k=1000.0).add_quantum(), 5),
], ids=["thermal 3", "thermal 5", "2 quanta 5", "3 quanta 7", "thermal 4",
        "1 quantum 4", "one photon on a warm mode 5"])
def test_a_modes_frames_are_exactly_symmetric_in_the_sets_order(chain, nodes):
    """`engines/vibration-frames.md` § 4: every state's rule exactly
    symmetric -- an odd rule's middle node 0 exactly, its middle frame the
    relaxed geometry bit for bit; each pair ``q_- = -q_+`` exactly, its two
    weights equal -- in the order ``(0, +q1, -q1, +q2, -q2, ...)``; an even
    rule's frame 0 the relaxed geometry prepended at weight 0.  THE SILENT
    FAILURE: frame 0 a near-copy of the relaxed geometry, a second reference
    for a calculation, or an odd response that does not cancel."""
    v = _model_vibration()
    f = v.mode(2).bind(chain).frames(nodes)
    q, w = f.q_amu12_ang[:, 0], f.weights
    assert q[0] == 0.0 and np.array_equal(f.positions_ang[0], v.positions_ang)
    assert w[0] == 0.0 if nodes % 2 == 0 else w[0] > 0.0
    assert np.array_equal(q[2::2], -q[1::2])
    assert np.array_equal(w[2::2], w[1::2])
    assert np.all(np.diff(np.abs(q[1::2])) > 0.0) and np.all(q[1::2] > 0.0)
    assert len(q) == nodes + (nodes % 2 == 0)


@pytest.mark.parametrize("ratio", [1.5, 2.0, 3.0])
def test_frames_re_weighted_to_another_state_reproduce_its_averages(ratio):
    """Science § 5.4; `engines/vibration-frames.md` § 7: three, five and
    seven frames written for a mode's ground state, a bell curve of spread
    ``Q_zp``, re-weighted to a thermal state ``ratio`` times as wide (``2
    nbar + 1 = ratio^2``) -- the weights reproduce its averages of ``1 ...
    Q^(m-1)``, and of ``Q^m``, odd, the frames and the state both
    symmetric: exact to degree m; the share of it beyond the outermost
    frames ``erfc(q_max / ratio Q_zp sqrt 2)``, said; a weight below zero
    said wherever one is.  THE SILENT FAILURE: a re-averaged number with
    the motion the frames never reached left unsaid."""
    m = _model_vibration().mode(2)
    q_zp = m.zero_point_amplitude_amu12_ang
    bell = m.bind(states.ground())
    wide = m.bind(states.thermal(mean_quanta=(ratio ** 2 - 1.0) / 2.0))
    for nodes in (3, 5, 7):
        q = bell.frames(nodes).q_amu12_ang[:, 0]
        w = wide.weights_at(q)
        assert w.exact_to_degree == len(q)
        for k in range(len(q) + 1):
            terms = w.weights * q ** k       # odd k: terms cancelling to 0
            assert float(terms.sum()) == pytest.approx(
                wide.distribution.moment(k), rel=1e-9,
                abs=1e-12 * float(np.abs(terms).sum()))
        assert w.beyond == pytest.approx(
            math.erfc(q.max() / (ratio * q_zp * math.sqrt(2.0))), rel=1e-9)
        assert any("beyond the outermost frames" in s for s in w.said)
        below = {f"frame {i + 1} of {len(q)}"
                 for i, x in enumerate(w.weights) if x < -1e-12}
        assert {s.split("'s weight")[0] for s in w.said
                if "below zero" in s} == below
    with pytest.raises(ValueError, match="frame 2 of 3 and frame 3 of 3 sit "
                                         "at one position"):
        wide.weights_at([0.0, 1.0, 1.0])


@pytest.mark.parametrize("noun", ["frame", "node"])
def test_frames_at_one_position_are_refused_in_their_own_words(noun):
    """`engines/vibration-frames.md` § 7, § 9.1 module 3: frames no weights
    can be found for -- two at one position, or none -- are refused by the
    distribution's one check (`points_weights`), in the frames' words or the
    probe's nodes', each named from 1, the coordinate in its unit.  THE
    SILENT FAILURE: one check worded twice, the two drifting apart."""
    d = h2_mode(700.0).bind(states.thermal(temperature_k=300.0)).distribution
    with pytest.raises(ValueError) as refused:
        V.weights_of_frames(d, [0.1, -0.1, 0.1], noun=noun)
    assert str(refused.value) == (
        f"{noun} 1 of 3 and {noun} 3 of 3 sit at one position, q = 0.1 "
        f"amu½·Å: no weights separate them")
    with pytest.raises(ValueError) as none:
        V.weights_of_frames(d, [], noun=noun)
    assert str(none.value) == f"weights need one {noun} at least"


def test_snapshots_of_a_thermal_motion_have_the_sciences_covariance():
    """Science § 2b.5, § 2c.1: every mode thermal, independent -- the
    snapshots' coordinates uncorrelated, each of variance ``sigma_k^2``;
    each atom's displacement covariance ``sum_k sigma_k^2 L_k,A L_k,A^T``;
    frame 0 the relaxed geometry at weight 0, then ``1/N`` each.  THE SILENT
    FAILURE: modes drawn with one shared number, correlated where the
    harmonic picture has them independent."""
    v = _model_vibration()
    motion = v.motion(_WARM)
    snaps = motion.sample(40000, seed=3, antithetic=False)
    assert snaps.weights[0] == 0.0 and np.array_equal(
        snaps.positions_ang[0], v.positions_ang)
    assert snaps.weights[1:] == pytest.approx(np.full(40000, 1 / 40000))
    q = snaps.q_amu12_ang[1:]
    sigma = np.array([motion.distributions[k].spread_amu12_ang
                      for k in snaps.mode_index_1based])
    sigma2 = sigma ** 2
    cov = np.cov(q.T)
    # each mode's variance within five of its own standard errors, and every
    # pair uncorrelated within five of theirs
    assert np.all(np.abs(np.diag(cov) - sigma2)
                  < 5 * sigma2 * math.sqrt(2 / 40000))
    off = ~np.eye(3, dtype=bool)
    assert np.all(np.abs(cov[off])
                  < 5 * np.outer(sigma, sigma)[off] / math.sqrt(40000))
    rows = np.stack([v.mode(k).eigenvector_canonical_over_atoms_per_amu12
                     for k in (1, 2, 3)])
    expected = np.einsum("k,ki,kj->ij", sigma2, rows[:, 1], rows[:, 1])
    moves = snaps.atom_moves_ang[1:, 1]
    centred = moves - moves.mean(axis=0)
    products = centred[:, :, None] * centred[:, None, :]
    # each element within five of its own standard errors
    assert np.all(np.abs(products.mean(axis=0) - expected)
                  < 5 * products.std(axis=0) / math.sqrt(40000))


def test_snapshots_keep_a_held_atom_still(tmp_path):
    """Science § 2d.7 item 3; `engines/vibration-frames.md` § 3.1, § 5: the
    modes are over the free atoms, every mode zero on a held one, so in
    every snapshot -- mirrored pairs, a mode set apart in a state of its own
    among them -- the held atom sits where frame 0 has it, bit for bit, its
    move exactly zero, while the free atoms move; the set is written so,
    saying nothing of a held atom moved, and read back so.  THE SILENT
    FAILURE: an electrode atom shifted in a snapshot set a transport
    calculation cites -- its frames no longer the junction its leads were
    computed for."""
    from support.model_vibration import model_vibration
    from molbuilder.postprocess import read_frame_set, write_frame_set
    v = model_vibration(held=True)
    held = [i for i in range(len(v.masses_amu)) if i not in v.free_atom_idxs]
    assert held == [3]
    snaps = v.motion(_WARM).with_mode(1, states.level(1)).sample(
        64, seed=17, antithetic=True)
    p = snaps.positions_ang
    assert np.array_equal(p[:, held], np.broadcast_to(p[:1, held], p[:, held].shape))
    assert np.array_equal(p[0], v.positions_ang)
    assert not np.any(snaps.atom_moves_ang[:, held])
    assert np.all(np.abs(snaps.atom_moves_ang[1:, list(v.free_atom_idxs)])
                  .max(axis=(1, 2)) > 0.0)
    written = write_frame_set(tmp_path / "held.xyz", snaps)
    assert not any("held atom" in s for s in written.said), written.said
    back = read_frame_set(written.path, vibration=v)
    w = back.written_positions_ang
    assert np.array_equal(w[:, held], np.broadcast_to(w[:1, held], w[:, held].shape))


def test_mirrored_pairs_cancel_the_odd_part_exactly():
    """Science § 5.5: each snapshot followed by its mirror, every ``Q``
    negated -- each pair's coordinates sum to zero exactly, a response odd
    in ``Q`` averages to zero exactly; ``parts`` gives a purely odd
    response no even part and a purely even one no odd part; the error of a
    paired set from its pair means, ``X(Q) X(-Q) = 1`` making the pair
    means' variance ``(<X^2> + 1)/2 - <X>^2`` known before the draw.  THE
    SILENT FAILURE: a paired set's error from its frames as if independent,
    wrong both ways."""
    v = _model_vibration()
    motion = v.motion(_WARM)
    snaps = motion.sample(80000, seed=4, antithetic=True)
    q = snaps.q_amu12_ang
    assert np.all(q[1::2] + q[2::2] == 0.0)
    odd = q @ np.array([1.0, -2.0, 0.5])
    assert snaps.standard_error(odd).value == 0.0
    assert snaps.parts(odd).even == 0.0
    assert snaps.parts(q[:, 0] ** 2).odd == 0.0
    a = np.array([0.8, -0.6, 1.1])
    x = np.exp(q @ a)
    sigma2 = np.array([motion.distributions[k].spread_amu12_ang ** 2
                       for k in snaps.mode_index_1based])
    mean = math.exp(float(a ** 2 @ sigma2) / 2)
    mean_sq = math.exp(2 * float(a ** 2 @ sigma2))
    variance = (mean_sq + 1) / 2 - mean ** 2
    pair_means = (x[1::2] + x[2::2]) / 2
    spread = (pair_means - pair_means.mean()) ** 2
    # the pair means' variance against the closed form, within five of the
    # variance estimate's own standard errors -- 40 000 pairs, so an error
    # off by sqrt(2) is far outside them
    assert abs(snaps.standard_error(x).error ** 2 * 40000 - variance) < \
        5 * spread.std() / math.sqrt(40000)
    with pytest.raises(ValueError, match="even"):
        motion.sample(7, seed=4, antithetic=True)


def test_a_seed_holds_a_set_and_its_continuation():
    """`engines/vibration-frames.md` § 3.3: the same seed, the same frames;
    ``sample(2N)`` beginning with ``sample(N)``, pairs or not; ``start=N``
    its next ``N``; a mode set apart leaving every other mode's column as it
    was.  THE SILENT FAILURE: a set and its variation differing in every
    mode's draws, the difference drowned in their spread."""
    v = _model_vibration()
    motion = v.motion(_WARM)
    for pairs in (False, True):
        whole = motion.sample(16, seed=7, antithetic=pairs)
        first = motion.sample(8, seed=7, antithetic=pairs)
        rest = motion.sample(8, seed=7, antithetic=pairs, start=8)
        assert np.array_equal(whole.q_amu12_ang[:9], first.q_amu12_ang)
        assert np.array_equal(whole.q_amu12_ang[9:], rest.q_amu12_ang[1:])
    apart = motion.with_mode(2, states.level(3)).sample(16, seed=7,
                                                 antithetic=False)
    base = motion.sample(16, seed=7, antithetic=False)
    assert np.array_equal(apart.q_amu12_ang[:, [0, 2]],
                          base.q_amu12_ang[:, [0, 2]])


def test_every_analysis_takes_one_value_per_frame_frame_0_first():
    """`engines/vibration-frames.md` § 3.3, § 7: an analysis takes a
    calculation's values whole, one per frame, frame 0 first, and leaves the
    reference out; a value missing drops its pair, said.  THE SILENT
    FAILURE:
    frame 0 counted as a snapshot, or the values read one frame off."""
    motion = _model_vibration().motion(_WARM)
    snaps = motion.sample(6, seed=1, antithetic=True)
    values = np.array([1e9, 1.0, 3.0, 2.0, 2.0, 5.0, 1.0])
    est = snaps.standard_error(values)
    assert (est.value, est.n) == (pytest.approx(14.0 / 6.0), 6)
    values[3] = np.nan
    gone = snaps.standard_error(values)
    assert (gone.value, gone.n) == (pytest.approx(10.0 / 4.0), 4)
    assert gone.said and "pair" in gone.said[0]
    with pytest.raises(ValueError, match="one value per frame"):
        snaps.standard_error(values[1:])


def test_a_motion_says_what_it_takes_and_refuses_by_name():
    """`engines/vibration-frames.md` § 3.1: none left to move refused; an
    open start taking the record's temperature, said; a state of
    another mode refused, naming both; a mode set apart twice taking the
    later call's state, said.  THE SILENT FAILURE: a motion at a temperature
    no one named, unsaid, or mode 3's state drawn as mode 2's."""
    v = _model_vibration()
    motion = v.motion(states.thermal())
    assert (motion.temperature_k, motion.temperature_from) == (
        300.0, "the record's")
    assert any("the record's" in s for s in motion.said)
    again = motion.with_mode(1, states.level(2)).with_mode(
        1, states.thermal(temperature_k=77.0))
    assert any("set apart again" in s for s in again.said)
    assert again.distributions[1].temperature_k == 77.0
    with pytest.raises(ValueError, match="takes a state of mode 2 of "
                                         "this vibration; got mode 3's"):
        motion.with_mode(2, v.mode(3).bind(_WARM))
    with pytest.raises(ValueError, match="real mode to move"):
        v.motion(_WARM, modes=[])


def test_a_motions_background_is_bound_to_every_real_mode():
    """`engines/vibration-frames.md` § 3.1: ``v.motion(chain)`` binds the
    one chain to every real mode, each on its own oscillator -- one photon
    on every warm mode at the record's temperature is ``2 nbar_k + 1``
    quanta at each mode's own frequency (science § 2e.2, Bose and Einstein
    by CODATA), the record's temperature said in each mode's words and the
    background's; a classical chain the classical bell curve on every mode,
    ``sqrt(k_B T) / omega_k``; a distribution of ``x`` every mode's own in
    its ``Q_zp``, no temperature.  THE SILENT FAILURES: every mode given the
    first mode's numbers, or a classical background drawn quantum."""
    v = _model_vibration()
    chain = states.thermal().add_quantum()
    motion = v.motion(chain)
    assert motion.background is chain and motion.classical is False
    assert (motion.temperature_k, motion.temperature_from) == (
        300.0, "the record's")
    words = motion.background_words
    assert "thermal at 300 K, the record's temperature" in words and \
        "one quantum added" in words, words
    assert list(motion.distributions) == [1, 2, 3]
    for k, d in motion.distributions.items():
        nu = v.mode(k).frequency_cm1
        assert d.mode.index_1based == k
        assert d.mean_quanta == pytest.approx(
            2.0 * _n_codata(nu, 300.0) + 1.0, rel=1e-6), k
        assert "the record's temperature" in d.words, d.words
    classical = v.motion(states.classical_thermal(temperature_k=300.0))
    assert classical.classical is True
    for k, d in classical.distributions.items():
        assert d.mean_quanta is None
        assert d.spread_amu12_ang == pytest.approx(
            math.sqrt(codata.k * 300.0 / AMU_KG)
            / omega_si(v.mode(k).frequency_cm1) * 1e10, rel=1e-6), k
    own = v.motion(dist.Gaussian(1.0))
    assert (own.temperature_k, own.temperature_from, own.classical) == (
        None, None, False)
    assert "the person's own" in own.background_words
    for k, d in own.distributions.items():
        assert d.spread_amu12_ang == pytest.approx(
            q_zp_codata(v.mode(k).frequency_cm1), rel=1e-6), k


def test_a_vibrations_geometry_and_its_frequencies_scaled():
    """`engines/vibration-record.md` § 6, `engines/vibration-frames.md`
    § 3.2: a geometry for coordinates the person gives, ``R^0 + sum_k Q_k
    L_k``, modes by number; every frequency scaled at once, each pattern
    kept, the result's own frequency kept beside it, ``Q_zp`` from the new
    one; a mode the result does not have refused by name.  THE SILENT FAILURE: a scaled set's frames placed
    for the result's frequency while saying the scaled one."""
    v = _model_vibration()
    l2 = v.mode(2).eigenvector_canonical_over_atoms_per_amu12
    l3 = v.mode(3).eigenvector_canonical_over_atoms_per_amu12
    assert np.array_equal(v.displaced({}), v.positions_ang)
    assert v.displaced({2: 0.1, 3: -0.05}) == pytest.approx(
        v.positions_ang + 0.1 * l2 - 0.05 * l3, abs=1e-15)
    scaled = v.with_frequency_scale(0.96)
    m = scaled.mode(2)
    assert (m.frequency_cm1, m.result_frequency_cm1) == (
        pytest.approx(672.0), 700.0)
    assert m.zero_point_amplitude_amu12_ang == pytest.approx(
        q_zp_codata(672.0), rel=1e-7)
    assert scaled.frequency_scale == pytest.approx(0.96)
    with pytest.raises(ValueError, match="no mode 9"):
        v.mode(9)


#: WHAT A VIBRATION'S OWN CALLS REFUSE BY NAME, a row each (`engines/
#: vibration-record.md` § 6; `engines/vibration-frames.md` § 9.1, *Four
#: facts*: a number is one finite real number, never a truth value or a
#: text; a mode's number an integer, 1 or more -- `units.whole_number`'s
#: words): the call on the model, and its words.  A frame's coordinate, the
#: weights', the bond check's and the outermost move's, is a number too
#: (`distribution._checked_points`).
_WARM_MODE_2 = (lambda v: v.mode(2).bind(
    states.thermal(temperature_k=300.0)))
_VIBRATION_REFUSALS = {
    "a coordinate that is a truth value": (
        lambda v: v.displaced({2: True}),
        "mode 2's coordinate is a number, in amu½·Å; got True"),
    "a coordinate in words": (
        lambda v: v.displaced({2: "x"}),
        "mode 2's coordinate is a number, in amu½·Å; got 'x'"),
    "a coordinate of none": (
        lambda v: v.displaced({2: None}),
        "mode 2's coordinate is a number, in amu½·Å; got None"),
    "a frequency scale that is a truth value": (
        lambda v: v.with_frequency_scale(True),
        "a frequency scale is a positive number; got True"),
    "a frequency scale in words": (
        lambda v: v.with_frequency_scale("0.96"),
        "a frequency scale is a positive number; got '0.96'"),
    "a frequency scale of NaN": (
        lambda v: v.with_frequency_scale(float("nan")),
        "a frequency scale is a positive number; got nan"),
    "a mode's number written as a float": (
        lambda v: v.mode(2.0),
        "a mode's number is a whole number, 1 or more; got 2.0"),
    "a mode's number of an infinity": (
        lambda v: v.mode(float("inf")),
        "a mode's number is a whole number, 1 or more; got inf"),
    "a mode's number of NaN": (
        lambda v: v.mode(float("nan")),
        "a mode's number is a whole number, 1 or more; got nan"),
    "a mode's number in words": (
        lambda v: v.mode("2"),
        "a mode's number is a whole number, 1 or more; got '2'"),
    "a mode's number that is a truth value": (
        lambda v: v.mode(True),
        "a mode's number is a whole number, 1 or more; got True"),
    "a mode's number written as a float, in a selection": (
        lambda v: v.mode_selection().only([2.0]),
        "a mode's number is a whole number, 1 or more; got 2.0"),
    "a frame's coordinate that is a truth value, its weights asked": (
        lambda v: _WARM_MODE_2(v).weights_at([True, 0.2, -0.2]),
        "each frame's coordinate is a finite number, never a truth value or "
        "a text; got [True, 0.2, -0.2]"),
    "a frame's coordinate in words, its weights asked": (
        lambda v: _WARM_MODE_2(v).weights_at("0.1"),
        "each frame's coordinate is a finite number, never a truth value or "
        "a text; got '0.1'"),
    "a frame's coordinate of NaN, its weights asked": (
        lambda v: _WARM_MODE_2(v).weights_at([float("nan"), 0.2, -0.2]),
        "each frame's coordinate is a finite number, never a truth value or "
        "a text; got [nan, 0.2, -0.2]"),
    "a coordinate that is a truth value, the bond check asked": (
        lambda v: v.mode(2).bond_stretches(True),
        "each frame's coordinate is a finite number, never a truth value or "
        "a text; got True"),
    "a coordinate in words, the bond check asked": (
        lambda v: v.mode(2).bond_stretches("0.4725"),
        "each frame's coordinate is a finite number, never a truth value or "
        "a text; got '0.4725'"),
    "a coordinate of NaN, the bond check asked": (
        lambda v: v.mode(2).bond_stretches(float("nan")),
        "each frame's coordinate is a finite number, never a truth value or "
        "a text; got nan"),
    "a coordinate that is a truth value, the outermost move asked": (
        lambda v: V.outermost_move_ang(
            True, v.mode(2).eigenvector_canonical_over_atoms_per_amu12),
        "each point's coordinate is a finite number, never a truth value or "
        "a text; got True"),
}


@pytest.mark.parametrize("row", list(_VIBRATION_REFUSALS))
def test_a_value_a_vibrations_calls_cannot_take_is_refused_by_name(row):
    """`engines/vibration-record.md` § 6; `model/datafiles.md`
    § 2c (one door, `units.finite_number`, `units` the home
    of what a number is: `docs/architecture.md` § 3): a coordinate -- a
    mode's in a geometry, a frame's where its weights, its bond check or its
    outermost move is asked -- and a frequency scale are numbers -- a truth
    value, a text, NaN or ``None`` refused by name -- and a mode's number is an
    integer, 1 or more, as every count is: ``2.0`` is refused, never read as
    mode 2.  THE SILENT FAILURES: ``True`` read as a scale of 1 or a
    coordinate of 1 (an outermost move of one amu½·Å), ``"0.96"`` taken
    where the next door refuses it, a NaN coordinate giving NaN weights,
    mode ``2.0`` taken by one door and refused by another."""
    call, words = _VIBRATION_REFUSALS[row]
    with pytest.raises(ValueError) as refused:
        call(_model_vibration())
    assert str(refused.value) == words


def test_a_number_numpy_holds_is_taken_at_every_door():
    """`model/datafiles.md` § 2c: a number is any
    finite real, numpy's too -- a float32 scale, an int64 mode number, a
    float32 coordinate -- each taken as the number it is.  THE SILENT
    FAILURE: a number read from an array refused as no number."""
    v = _model_vibration()
    assert v.with_frequency_scale(np.float32(0.5)).frequency_scale == 0.5
    assert v.mode(np.int64(2)) is v.mode(2)
    l2 = v.mode(2).eigenvector_canonical_over_atoms_per_amu12
    assert np.array_equal(v.displaced({np.int64(2): np.float32(0.25)}),
                          v.positions_ang + 0.25 * l2)


#: EACH ROW: a door given a numpy value it refuses, and the plain number
#: its refusal says it as (`engines/vibration-frames.md` § 9.1, *Four
#: facts*: `units.given_words`).
_NUMPY_SAID_PLAINLY = {
    "a mode's number": (lambda v: v.mode(np.float64(2.0)), "got 2.0"),
    "a mode's number held in a 0-d array, said as one": (
        lambda v: v.mode(np.array(2)), "got array(2)"),
    "frequencies in an array of Python objects, said as one": (
        lambda v: oscillator.bose_einstein_mean_quanta(
            np.array([200.0, -300.0], dtype=object), 300.0),
        "got array([200.0, -300.0], dtype=object)"),
    "three runs' frequencies, every axis cut as numpy prints one": (
        lambda v: oscillator.bose_einstein_mean_quanta(
            np.r_[np.ones(2690), -1.0].reshape(3, 897), 300.0),
        "got [[1.0, 1.0, 1.0, ..., 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, ..., "
        "1.0, 1.0, 1.0], [1.0, 1.0, 1.0, ..., 1.0, 1.0, -1.0]]"),
    "a temperature in a 0-d array of Python objects, said as one": (
        lambda v: oscillator.checked_temperature_k(
            np.array(-1.0, dtype=object)),
        "got array(-1.0, dtype=object)"),
    "a column of 2000 counts in a matrix, cut by its rows": (
        lambda v: whole_number(np.matrix(np.arange(2000.0)).T, "a count", 0),
        "got [[0.0], [1.0], [2.0], ..., [1997.0], [1998.0], [1999.0]]"),
    "2000 frequencies, a list holding itself among them": (
        lambda v: oscillator.bose_einstein_mean_quanta(
            _objects_holding_a_list_that_holds_itself(), 300.0),
        "got array([[[...]], 1.0, 1.0, ..., 1.0, 1.0, 1.0], dtype=object)"),
    "frequencies read by xarray from a result's data file, an imaginary "
    "mode among them": (
        lambda v: oscillator.bose_einstein_mean_quanta(
            __import__("xarray").DataArray([-338.08, 400.0], dims="mode"),
            300.0),
        "got [-338.08, 400.0]"),
    "a value that breaks when read, as Python writes it": (
        lambda v: whole_number(_breaks_when_read(), "a count", 0),
        "got <a value that breaks when read>"),
    "a list holding itself, as Python writes it": (
        lambda v: whole_number(_holding_itself(), "a count", 0),
        "got [1, [...]]"),
    "a temperature": (
        lambda v: oscillator.checked_temperature_k(np.float64(-1.0)),
        "got -1.0"),
    "a frequency scale": (
        lambda v: v.with_frequency_scale(np.float64(-0.5)), "got -0.5"),
    "a mass": (lambda v: v.with_masses({0: np.float64(-1.0)}),
               "not -1.0 for"),
    "an activity share": (lambda v: read_share(np.float64(2.0)),
                          "not 2.0"),
    "a coordinate": (
        lambda v: v.displaced({2: np.array([1.0, 2.0])}),
        "got [1.0, 2.0]"),
    "a set's rotation": (
        lambda v: springs_pyramid().with_set_turned(
            (2, 3), np.array([[1.0, 0.0], [0.0, 2.0]])),
        "got [[1.0, 0.0], [0.0, 2.0]]"),
    "a window's ends, frequencies the vibration states": (
        lambda v: v.mode_selection().window(np.float64(900.0),
                                            np.float64(500.0)),
        "got 900.0 and 500.0"),
    "masses that are no mapping": (
        lambda v: v.with_masses(np.array([12.0, 1.0])), "not [12.0, 1.0]"),
    "a zero-point amplitude's frequency": (
        lambda v: oscillator.zero_point_amplitude_amu12_ang(
            np.float64("nan")), "got nan"),
    "a chain placed on a frequency": (
        lambda v: states.thermal(temperature_k=300.0).on(np.float64(700.0)),
        "got 700.0"),
    "an oscillator's frequency": (lambda v: Oscillator(np.float64(-200.0)),
                                  "got -200.0"),
    "a numpy class given for a count, said as Python writes a class": (
        lambda v: whole_number(np.int64, "a count", 0),
        "got <class 'numpy.int64'>"),
    "an oscillator given two frequencies": (
        lambda v: Oscillator(np.array([700.0, 800.0])), "got [700.0, 800.0]"),
    "a Gaussian's width": (lambda v: dist.Gaussian(np.float64(-1.0)),
                           "got -1.0"),
    "a distribution's scale": (
        lambda v: dist.Gaussian(1.0).scaled(np.float64(0.0)), "got 0.0"),
    "a spread's quanta": (
        lambda v: oscillator.spread_of_quanta(1.0, np.float64(-1.0)),
        "got -1.0"),
    "a record typed by hand, its family misspelled": (
        lambda v: dist.from_record({"family": "Gausian",
                                    "sigma": np.float64(0.7)}),
        "'sigma': 0.7"),
    "a long double, a number no Python number holds": (
        lambda v: oscillator.checked_temperature_k(np.longdouble(-1.0)),
        "got -1.0"),
    "an array of 3001 frequencies, by its ends as numpy prints one": (
        lambda v: oscillator.bose_einstein_mean_quanta(
            np.r_[np.arange(1.0, 3001.0), -1.0], 300.0),
        "got [1.0, 2.0, 3.0, ..., 2999.0, 3000.0, -1.0]"),
}


def _objects_holding_a_list_that_holds_itself():
    a = np.empty(2000, dtype=object)
    a[:] = 1.0
    a[0] = []
    a[0].append(a[0])
    return a


class _breaks_when_read:
    """Carries a dtype and an ``__array__`` that raises, as a GPU tensor
    holding a gradient does."""
    dtype = "float64"

    def __array__(self):
        raise RuntimeError("cannot be read as an array")

    def __repr__(self):
        return "<a value that breaks when read>"


def _holding_itself():
    a = [1]
    a.append(a)
    return a


@pytest.mark.parametrize("row", list(_NUMPY_SAID_PLAINLY))
def test_a_numpy_value_refused_is_said_as_the_plain_number(row):
    """`model/datafiles.md` § 2c: a refusal quotes
    what it was given one way -- a numpy number as the plain number it
    holds, a numpy array as its list.  THE SILENT FAILURE: a person told
    *got np.float64(-1.0)* by one door and *got -1.0* by the next, numpy's
    spelling of the type in the place of the value; a value refused for
    being an array quoted as the number it holds, the refusal contradicting
    itself; a refusal that breaks on what it quotes (a class, a long
    double, a list holding itself); a refused array of 3000 numbers quoted
    whole."""
    call, said = _NUMPY_SAID_PLAINLY[row]
    with pytest.raises(ValueError) as refused:
        call(_model_vibration())
    words = str(refused.value)
    assert said in words and "np." not in words and (
        "array(" in said or "array(" not in words), words


def test_what_reading_a_vibration_said_is_kept_by_its_views():
    """`engines/vibration-record.md` § 6: ``v.said`` -- which run a
    folder was read as -- is kept by the views of the same read, at another
    scale and at other masses, as ``read_path`` is.  THE SILENT FAILURE: a
    scaled vibration saying nothing of the run it was read from."""
    v = replace(springs_water(), said=("read P/water/01_freq/run-1, the "
                                       "stage's newest run",))
    assert v.with_frequency_scale(0.96).said == v.said
    assert v.with_masses({1: M_D}).said == v.said


#: A MODE SET APART WITH AN OPEN START (`engines/vibration-frames.md` § 2's
#: table, § 3.1): the motion's background, the chain set apart on mode 2
#: (700 cm-1), and the temperature its start takes and from where -- the
#: motion's, or for a background of no temperature the record's (300 K) --
#: with the mean quanta the start gives there (None: none counted).
_SET_APART = {
    "a thermal background": (
        states.thermal(temperature_k=77.0), states.thermal(),
        (77.0, "the motion's"), lambda: _n_codata(700.0, 77.0)),
    "a background at the record's temperature": (
        states.thermal(), states.thermal(),
        (300.0, "the motion's"), lambda: _n_codata(700.0, 300.0)),
    "a classical background": (
        states.classical_thermal(temperature_k=500.0),
        states.classical_thermal(), (500.0, "the motion's"), lambda: None),
    "a classical background, n quanta set apart": (
        states.classical_thermal(temperature_k=500.0), states.level(1),
        (None, None), lambda: 1.0),
    "a ground-state background": (
        states.ground(), states.thermal(), (300.0, "the record's"),
        lambda: _n_codata(700.0, 300.0)),
    "a level background": (
        states.level(1), states.thermal().add_quantum(),
        (300.0, "the record's"), lambda: 2.0 * _n_codata(700.0, 300.0) + 1.0),
    "a distribution background": (
        dist.Gaussian(1.0), states.thermal(), (300.0, "the record's"),
        lambda: _n_codata(700.0, 300.0)),
}


@pytest.mark.parametrize("case", list(_SET_APART))
def test_a_mode_set_apart_takes_the_motions_temperature_or_the_records(case):
    """`engines/vibration-frames.md` § 2's table, § 3.1: ``with_mode(k,
    chain)`` binds the chain to mode k, an open start taking the motion's
    temperature -- its background's start's, said ``the motion's`` in the
    mode's words and the set's ``set_apart_modes`` -- or, for a motion whose
    background has none (the ground state, a level, a distribution), the
    record's; a mode set apart keeps its own form, a level quantum in a
    classical motion, a classical start classical.  THE SILENT FAILURE: a
    mode set apart in a 77 K motion drawn at the record's 300 K."""
    background, apart, temperature, mean = _SET_APART[case]
    motion = _model_vibration().motion(background).with_mode(2, apart)
    d = motion.distributions[2]
    assert (d.temperature_k, d.temperature_from) == temperature
    assert d.state.is_classical == apart.is_classical
    if mean() is None:
        assert d.mean_quanta is None
    else:
        assert d.mean_quanta == pytest.approx(mean(), rel=1e-6)
    if temperature[1] is not None:
        said = f"{temperature[1]} temperature"
        assert said in d.words and said in motion.set_apart_modes, (
            d.words, motion.set_apart_modes)


def test_a_mode_set_apart_in_a_motion_of_no_temperature_needs_the_records():
    """`engines/vibration-frames.md` § 2: an open start set apart in a
    motion of no temperature, on a record stating none, is refused by name
    (*name a temperature: the record states none*).  THE SILENT FAILURE: a
    temperature taken from nowhere."""
    motion = _model_vibration(record_temperature_k=None).motion(
        states.ground())
    with pytest.raises(ValueError, match="name a temperature: the record "
                                         "states none"):
        motion.with_mode(2, states.thermal())


def test_what_a_set_says():
    """`engines/vibration-frames.md` § 3.3, § 4: a snapshot set says its
    largest single-atom move, its frame and the mode moving it most -- 0 at
    frame 0 -- beside each mode's spread; a mode's frames say their
    outermost move; an imaginary mode is left out of a motion and said; an
    odd start with pairs refused.  THE SILENT FAILURE: a frame named one
    off, or an imaginary mode drawn as if it had a harmonic state."""
    v = _model_vibration()
    snaps = v.motion(_WARM).sample(16, seed=8, antithetic=False)
    largest = snaps.max_atom_displacement_ang
    i = int(np.argmax(largest))
    assert snaps.max_atom_mode_index_1based[0] == 0
    # A FRAME NAMED FROM 1, as every message names one (`model/structure.md`
    # § 2.2e).
    assert f"{largest[i]:.4f} Å, frame {i + 1} of {len(largest)}" \
        in snaps.said[0]
    frames = v.mode(3).bind(_WARM).frames(3)
    assert f"{frames.max_atom_displacement_ang.max():.4f} Å" in frames.said[0]
    imaginary = V.Vibration(
        modes=tuple(replace(m, frequency_cm1=-50.0, has_imag=True)
                    if m.index_1based == 1 else m for m in v.modes),
        free_atom_idxs=v.free_atom_idxs, masses_amu=v.masses_amu,
        element_symbols=v.element_symbols, positions_ang=v.positions_ang,
        record_temperature_k=300.0)
    motion = imaginary.motion(_WARM)
    assert list(motion.distributions) == [2, 3]
    assert any("mode 1 left out: imaginary" in s for s in motion.said)
    measured = imaginary.mode(1).with_frequency(50.0).bind(_WARM)
    back = motion.with_mode(1, measured)
    assert not any("left out" in s for s in back.said)
    with pytest.raises(ValueError, match="even start"):
        v.motion(_WARM).sample(4, seed=1, antithetic=True, start=3)


def test_a_motion_keeps_the_results_order_and_one_vibrations_states():
    """`engines/vibration-frames.md` § 3.1, § 3.3: a motion's modes in the
    result's order however it was built; a mode's state from a second read
    of the same result accepted as this vibration's, one from another
    vibration refused by name.  THE SILENT FAILURE: a set's columns in the
    order the calls were made, or one result read twice taken for two."""
    v = _model_vibration()
    motion = v.motion(_WARM, modes=[3, 1]).with_mode(2, states.level(1))
    assert list(motion.distributions) == [1, 2, 3]
    assert list(motion.sample(4, seed=1, antithetic=False)
                .mode_index_1based) == [1, 2, 3]
    cold = states.thermal(temperature_k=77.0)
    again = _model_vibration()
    assert motion.with_mode(2, again.mode(2).bind(cold)).distributions[
        2].temperature_k == 77.0
    other = v.with_frequency_scale(0.96)
    with pytest.raises(ValueError, match="of another vibration"):
        motion.with_mode(2, other.mode(2).bind(cold))


@pytest.mark.parametrize("chain", [
    states.thermal(mean_quanta=0.5), states.level(2),
    states.thermal(mean_quanta=0.5).add_quantum(),
], ids=["thermal", "n quanta", "one photon on a warm mode"])
@pytest.mark.parametrize("nodes", [3, 4, 5, 7])
def test_a_states_own_frames_weighted_for_it_are_its_own_rule(chain, nodes):
    """Science § 5.1, § 5.4; `engines/vibration-frames.md` § 7: frames placed
    for a state, weighted for that same state, are its own Gauss rule --
    their weights the rule's, exact to degree 2m - 1 on its m nodes -- and
    an odd rule's says nothing of frames placed for another motion: no
    share beyond, no blindness.  An even rule's prepended frame 0 at weight
    0 is never said below zero.  THE SILENT FAILURE: a set's own average
    re-weighted to its own state said to be extrapolated, or its zero
    weight said below zero."""
    state = _model_vibration().mode(2).bind(chain)
    f = state.frames(nodes)
    w = state.weights_at(f.q_amu12_ang[:, 0])
    assert w.weights == pytest.approx(f.weights, abs=1e-12)
    assert w.exact_to_degree == 2 * nodes - 1, w
    assert not any("below zero" in s for s in w.said), w.said
    if nodes % 2:
        assert w.said == (), w.said


def test_an_analysis_says_what_it_dropped_and_few_frames_say_their_degree():
    """`engines/vibration-frames.md` § 7; science § 5.4 item 2: a pair with
    a value missing left out of `parts`, the rest's stored weights scaled
    back to sum 1, both said; none left said; three
    frames re-weighted said to be blind to the shape, two exact only to
    degree 1; one mirrored pair said to have no error.  THE SILENT FAILURE:
    a split or an error from fewer pairs than the person thinks."""
    v = _model_vibration()
    snaps = v.motion(_WARM).sample(6, seed=1, antithetic=True)
    values = np.array([0.0, 1.0, 3.0, np.nan, 2.0, 5.0, 1.0])
    assert snaps.parts(values).said == ("1 pair left out: a value missing",
                                        "the rest's weights scaled back to "
                                        "sum 1")
    nothing = snaps.standard_error(np.full(7, np.nan))
    assert "no pair left" in nothing.said[-1] and math.isnan(nothing.error)
    m = v.mode(2)
    bell, wide = m.bind(states.ground()), m.bind(states.thermal(
        mean_quanta=1.5))
    three = wide.weights_at(bell.frames(3).q_amu12_ang[:, 0])
    assert any("three frames carry only the curvature" in s
               for s in three.said)
    q_zp = m.zero_point_amplitude_amu12_ang
    two = wide.weights_at([-q_zp, q_zp])
    assert any("two frames are exact only to degree 1" in s for s in two.said)
    pair = v.motion(_WARM).sample(2, seed=1, antithetic=True)
    assert any("one mirrored pair" in s for s in pair.said)


def test_the_mode_moving_a_frames_atom_most_is_judged_by_its_move():
    """`engines/vibration-frames.md` § 3.3: each frame's mode moving its
    most-moved atom most, by the move ``|Q_k L_k,A|`` at that atom -- not by
    the largest coordinate.  THE SILENT FAILURE: a soft mode's large
    coordinate named for a move another mode makes."""
    v = _model_vibration()
    snaps = v.motion(_WARM).sample(64, seed=8, antithetic=False)
    moves = np.linalg.norm(snaps.atom_moves_ang, axis=-1)
    expected, by_q = [], []
    for i in range(1, 65):
        atom = int(moves[i].argmax())
        each = [abs(snaps.q_amu12_ang[i, c]) * np.linalg.norm(
            v.mode(int(k)).eigenvector_canonical_over_atoms_per_amu12[atom])
            for c, k in enumerate(snaps.mode_index_1based)]
        expected.append(int(snaps.mode_index_1based[int(np.argmax(each))]))
        by_q.append(int(snaps.mode_index_1based[
            int(np.abs(snaps.q_amu12_ang[i]).argmax())]))
    assert list(snaps.max_atom_mode_index_1based[1:]) == expected
    assert expected != by_q


@pytest.mark.parametrize("n", [0, 1, 3])
def test_n_quantas_average_of_an_exponential_is_laguerres(n):
    """Science § 2b.5: over n quanta exactly, ``<e^{aQ}> = e^{lambda^2/2}
    L_n(-lambda^2)``, ``lambda = a Q_zp``, ``L_n`` Laguerre's polynomial --
    reached by the mode's state's own Gauss rule as its frames grow.  THE
    SILENT FAILURE: n quanta averaged as a bell curve of the same spread."""
    s = _model_vibration().mode(2).bind(states.level(n))
    lam = 0.8
    a = lam / s.mode.zero_point_amplitude_amu12_ang
    f = s.frames(14)
    got = float((f.weights * np.exp(a * f.q_amu12_ang[:, 0])).sum())
    assert got == pytest.approx(
        math.exp(lam ** 2 / 2) * special.eval_laguerre(n, -lam ** 2),
        rel=1e-10)


def test_the_refusals_the_contract_states():
    """`engines/vibration-frames.md` § 7: `parts` of a set drawn without
    pairs refused by name.  THE SILENT FAILURE: a split of an unpaired set
    read as an even and an odd part."""
    motion = _model_vibration().motion(_WARM)
    alone = motion.sample(8, seed=1, antithetic=False)
    with pytest.raises(ValueError, match="drawn alone"):
        alone.parts(np.zeros(9))


@pytest.mark.parametrize("steps, chosen", [
    (lambda s: s, [1, 2, 3]),
    (lambda s: s.window(500.0, None), [2, 3]),
    (lambda s: s.window(None, 1000.0), [1, 2]),
    (lambda s: s.window(500.0, None).add([1]).drop([3]), [1, 2]),
    (lambda s: s.drop([3]).window(500.0, None).add([1]), [1, 2]),
    (lambda s: s.only([3, 1]), [1, 3]),
    (lambda s: s.only([3, 1]).window(100.0, 1000.0), [1]),
    (lambda s: s.window(500.0, None).only([1, 2]), [2]),
    (lambda s: s.drop([2]).only([1, 2, 3]), [1, 3]),
], ids=["every real mode", "from 500 cm-1", "up to 1000 cm-1",
        "a window, one added, one dropped", "the same steps in another order",
        "only two, in the result's order", "only two, then a window",
        "a window, then only of what it left", "a drop, then only"])
def test_the_modes_that_move_are_chosen_in_steps(steps, chosen):
    """`engines/vibration-frames.md` § 3.1: a mode selection starts as every
    real mode and each step acts on what the step before left -- a window
    keeps the modes inside it (the model's modes at 120, 700 and 1600 cm-1),
    ``only`` keeps the listed, ``add`` and ``drop`` put in and take out --
    the final list in the result's order; the motion moves exactly those
    and says the steps.  THE SILENT FAILURE: a soft mode the person meant to
    leave out moving every snapshot."""
    v = _model_vibration()
    sel = steps(v.mode_selection())
    assert sel.final() == chosen
    motion = v.motion(_WARM, modes=sel)
    assert list(motion.distributions) == chosen
    assert any(s == "the modes chosen: " + "; ".join(sel.steps)
               for s in motion.said)


def test_a_mode_selections_steps_are_said_in_the_contracts_words():
    """`engines/vibration-frames.md` § 3.1: the steps said in order --
    *every real mode; from 500 cm⁻¹ up; mode 1 added; mode 3 dropped* --
    a window in the one wording of a window the Methods paragraph and the
    PySCF deck use too, an open one *every frequency*; the modes a step
    lists said as written, an empty list as no mode.  THE SILENT FAILURE: a
    set's record naming steps that are not the ones taken, or a window said
    one way in the set and another in the run's Methods."""
    v = _model_vibration()
    sel = v.mode_selection().window(500.0, None).add([1]).drop([3])
    assert sel.steps == ("every real mode", "from 500 cm⁻¹ up",
                         "mode 1 added", "mode 3 dropped")
    assert [v.mode_selection().window(*ends).steps[-1] for ends in (
        (None, 2000.0), (100.0, 2000.0), (None, None))] == [
        "up to 2000 cm⁻¹", "from 100 to 2000 cm⁻¹", "every frequency"]
    assert v.mode_selection().add([]).steps[-1] == "no mode added"
    assert [v.mode_selection().only([3, 1]).steps[-1],
            v.mode_selection().add([3, 1]).steps[-1]] == [
        "only modes 3 and 1", "modes 3 and 1 added"]


@pytest.mark.parametrize("make, refused", [
    (lambda v: v.mode_selection().window(2000.0, None).final(), "no mode"),
    (lambda v: v.mode_selection().drop([1, 2, 3]).final(), "no mode"),
    (lambda v: v.mode_selection().add([9]), "no mode 9"),
    (lambda v: v.mode_selection().add(True),
     "a mode's number is a whole number, 1 or more; got True"),
    (lambda v: v.mode_selection().window(900.0, 100.0), "high end"),
    (lambda v: v.mode_selection().window("50", None), "a number of cm⁻¹"),
    (lambda v: v.with_frequency_scale(0.96).motion(
        _WARM, modes=v.mode_selection()), "the vibration it was made from"),
], ids=["a window holding none", "every mode dropped", "a mode the result "
        "has none of", "a truth value for a mode", "a window backwards",
        "a window end in words",
        "a selection of another vibration"])
def test_a_mode_selection_that_moves_nothing_is_refused_by_name(make, refused):
    """`engines/vibration-frames.md` § 3.1: a selection that holds no mode
    at its end -- nothing would move -- a number the result holds no mode
    of, a window backwards or not in numbers, and a selection made of
    another vibration, each refused by name.  THE SILENT FAILURE: a motion
    of no mode, or of another molecule's."""
    with pytest.raises(ValueError, match=refused):
        make(_model_vibration())


# --------------------------------------------------------------------- #
#  The probe, at the frame rule's nodes (`engines/vibration-record.md`   #
#  § 4)                                                                  #
# --------------------------------------------------------------------- #

def _sigma_codata(nu_cm1: float, temperature_k: float) -> float:
    """The thermal spread ``Q_zp sqrt(2n + 1)`` at ``temperature_k``, from
    CODATA (science § 2a)."""
    return q_zp_codata(nu_cm1) * math.sqrt(2.0 * _n_codata(nu_cm1,
                                                           temperature_k) + 1)


def _hbar_omega_eh(nu_cm1: float) -> float:
    """``hbar omega`` in Hartree, from CODATA."""
    return codata.h * codata.c * nu_cm1 * 100.0 / HARTREE_J


#: SCIENCE § 5.1'S TABLE, as typed there: the Gauss-Hermite positions in
#: units of sigma, the middle first, and their weights -- four decimals and
#: five.
_GAUSS_HERMITE_TABLE = {
    5: ((0.0, 1.3556, 2.8570), (0.53333, 0.22208, 0.01126)),
    7: ((0.0, 1.1544, 2.3668, 3.7504), (0.45714, 0.24012, 0.03076, 0.00055)),
}


def _in_the_sets_order(middle_first):
    """``(0, x1, x2, ...)`` laid out as a set's nodes are, ``(0, +x1, -x1,
    +x2, -x2, ...)`` (`engines/vibration-frames.md` § 4)."""
    out = [middle_first[0]]
    for x in middle_first[1:]:
        out += [x, -x]
    return np.array(out)


def _weights_in_the_sets_order(middle_first):
    out = [middle_first[0]]
    for w in middle_first[1:]:
        out += [w, w]
    return np.array(out)


@pytest.mark.parametrize("nu", [1600.0, -1600.0], ids=["real", "imaginary"])
@pytest.mark.parametrize("nodes", [3, 5, 7])
def test_the_probes_nodes_are_its_thermal_states_gauss_hermite_rule(nodes,
                                                                    nu):
    """`engines/vibration-record.md` § 4: the probe computes at the nodes
    of the mode's thermal state at the probe's temperature -- three by default,
    0 and +-sqrt(3) sigma(T), weights 2/3, 1/6, 1/6; five or seven as science
    § 5.1's table states them -- in the set's order, sigma from CODATA; an
    imaginary mode at the width |omega| gives.  The counts offered are the
    frame-set doors' own.  THE SILENT FAILURE: a probe pushing each mode a
    length of its own choosing, or an imaginary mode probed at no width or
    another."""
    assert V.OFFERED_NODES == (3, 5, 7)
    q, w = V.probe_rule(nu, V.probe_state(300.0), nodes)
    sigma = _sigma_codata(abs(nu), 300.0)
    if nodes == 3:
        np.testing.assert_allclose(q, [0.0, math.sqrt(3) * sigma,
                                       -math.sqrt(3) * sigma], rtol=1e-6)
        np.testing.assert_allclose(w, [2 / 3, 1 / 6, 1 / 6], rtol=1e-9)
        return
    xs, ws = _GAUSS_HERMITE_TABLE[nodes]
    np.testing.assert_allclose(q, _in_the_sets_order(xs) * sigma, rtol=0,
                               atol=5e-5 * sigma)
    np.testing.assert_allclose(w, _weights_in_the_sets_order(ws), rtol=0,
                               atol=5e-6)


def _probed(mode, energies_of, *, nodes=3, temperature_k=300.0,
            scf_of=None, matches=None, failed=(), noise=1e-5, homo=0):
    """``mode`` probed as the deck records it (`engines/vibration-record.md`
    § 4): at the nodes of its thermal state, each node's orbital window the
    response ``energies_of(Q)`` and its SCF energy ``scf_of(Q)``, a node in
    ``failed`` recorded as failed -- its rows null -- and each orbital its
    own partner unless ``matches`` says otherwise; the record's derived
    values by the one derivation, as the writer states them."""
    state = V.probe_state(temperature_k)
    q, _ = V.probe_rule(mode.frequency_cm1, state, nodes)
    window = len(energies_of(0.0))
    block = {
        "state": state,
        "mo_energies_eh": [None if j in failed else
                           [float(e) for e in energies_of(x)]
                           for j, x in enumerate(q)],
        "scf_energies_eh": [None if j in failed else
                            float(scf_of(x) if scf_of else -1.0)
                            for j, x in enumerate(q)],
        "orbital_match": [None if j in failed else
                          (list(range(window)) if matches is None
                           else matches[j])
                          for j in range(len(q))],
        "homo_index_in_window": homo,
        "scf_conv_tol": noise ** 2, "scf_conv_tol_grad": noise}
    block.update(V.probe_derivations(mode.frequency_cm1, block))
    return replace(mode, probe_record=block).probe


def _poly(*coefficients):
    return lambda x: sum(c * x ** k for k, c in enumerate(coefficients))


def test_the_probes_average_slope_coupling_and_huang_rhys_are_the_closed_forms():
    """`engines/vibration-record.md` § 4's table on a response polynomial: the average over the
    state is exact through degree 5 for three nodes, ``a0 + a2 sigma^2 + 3
    a4 sigma^4``, its shift that less ``a0``; the slope is a central
    difference whose error is ``eps''' Q+^2 / 6``; ``g`` the slope times
    ``Q_zp``, ``S = (g / hbar omega)^2`` -- every number from CODATA.  THE
    SILENT FAILURE: an average over the wrong weights, a slope per Å of a
    display form, a coupling at another width."""
    mode = h2_mode(4400.0)
    sigma = _sigma_codata(4400.0, 300.0)
    a = (0.31, 0.02, 0.4, 0.7, 1.1, 2.3)       # degree 5: the average
    b = (0.52, -0.03, 0.2, 0.9, 0.0, 0.0)      # degree 3: the slope too
    p = _probed(mode, lambda x: [_poly(*a)(x), _poly(*b)(x)])
    want = [c[0] + c[2] * sigma ** 2 + 3 * c[4] * sigma ** 4 for c in (a, b)]
    np.testing.assert_allclose(p.average_eh, want, rtol=1e-6)
    np.testing.assert_allclose(p.shift_eh, [w - c[0] for w, c in
                                            zip(want, (a, b))], rtol=1e-5)
    q_plus = math.sqrt(3) * sigma
    slope = b[1] + 6 * b[3] * q_plus ** 2 / 6
    assert p.slope_eh_per_amu12_ang[1] == pytest.approx(slope, rel=1e-6)
    g = slope * q_zp_codata(4400.0)
    assert p.coupling_eh[1] == pytest.approx(g, rel=1e-6)
    assert p.huang_rhys[1] == pytest.approx((g / _hbar_omega_eh(4400.0)) ** 2,
                                            rel=1e-5)
    assert p.temperature_k == 300.0 and p.marks == [None, None]


def test_the_probes_harmonicity_reads_a_quartic_term():
    """`engines/vibration-record.md` § 4: the harmonicity ``(sum_j w_j E_j - E_0) / (omega^2
    sigma^2 / 2)`` is 1 on a harmonic energy and ``1 + kappa_4 sigma^2 / 4
    omega^2`` on ``E = omega^2 Q^2 / 2 + kappa_4 Q^4 / 24``, three nodes
    exact; omega^2 = hbar omega / 2 Q_zp^2 from CODATA.  THE SILENT FAILURE:
    a soft mode's straight-line nodes, whose energy the harmonic picture
    does not hold, read as harmonic."""
    mode = h2_mode(4400.0)
    sigma = _sigma_codata(4400.0, 300.0)
    w2 = _hbar_omega_eh(4400.0) / (2.0 * q_zp_codata(4400.0) ** 2)
    harmonic = _probed(mode, lambda x: [0.1, 0.2],
                       scf_of=lambda x: -1.17 + 0.5 * w2 * x ** 2)
    assert harmonic.harmonicity == pytest.approx(1.0, rel=1e-6)
    kappa4 = 0.2 * w2 / sigma ** 2
    quartic = _probed(mode, lambda x: [0.1, 0.2],
                      scf_of=lambda x: (-1.17 + 0.5 * w2 * x ** 2
                                        + kappa4 * x ** 4 / 24.0))
    assert quartic.harmonicity == pytest.approx(
        1.0 + kappa4 * sigma ** 2 / (4.0 * w2), rel=1e-6)


def test_the_probes_marks_and_the_even_share_below_the_noise():
    """`engines/vibration-record.md` § 4, the marks: an orbital within the SCF's noise of a
    neighbour at equilibrium is `degenerate`, one whose partner across the
    geometries is another orbital `reordered` -- each with its slope,
    coupling, Huang-Rhys factor and even part's share null; one whose two
    outer sides differ by no more than the noise is `noise`, its even part's
    share null and its slope stated; else the even part's share is ``|e+ +
    e- - 2 e0| / |e+ - e-|``.  THE SILENT FAILURE: water's antisymmetric
    stretch, whose two sides differ by some 10^-8 Eh, read as an even part's
    share of tens of thousands."""
    mode = h2_mode(4400.0)
    noise = 1e-5
    q_plus = math.sqrt(3) * _sigma_codata(4400.0, 300.0)
    p = _probed(mode, lambda x: [-0.50 + 0.01 * x + 0.04 * x ** 2,
                                 -0.30 + 1e-7 * x + 0.06 * x ** 2,
                                 0.10 + 0.02 * x, 0.10 + 2e-6 - 0.02 * x,
                                 0.40 + 0.03 * x, 0.55 - 0.01 * x],
                noise=noise,
                matches=[[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 5, 4],
                         [0, 1, 2, 3, 4, 5]])
    assert p.marks == [None, "noise", "degenerate", "degenerate",
                       "reordered", "reordered"]
    assert p.even_share[0] == pytest.approx(abs(0.04 * q_plus / 0.01),
                                            rel=1e-6)
    assert p.even_share[1] is None
    assert p.slope_eh_per_amu12_ang[1] == pytest.approx(1e-7, rel=1e-6)
    for k in (2, 3, 4, 5):
        assert p.slope_eh_per_amu12_ang[k] is None, k
        assert p.coupling_eh[k] is None and p.huang_rhys[k] is None, k
        assert p.even_share[k] is None, k
    assert p.noise_ratio[0] == pytest.approx(2 * 0.01 * q_plus / noise,
                                             rel=1e-6)


def test_a_marked_levels_shift_is_blank_in_the_views_and_kept_in_the_record():
    """`engines/vibration-record.md` § 4, the marks (the user, 2026-11-27: *"Blank in views, keep
    record"*): beside `degenerate` or `reordered` the window's energies at a
    node are not one level's, so the views leave its average and shift
    blank, and the gap's shift beside a marked HOMO or LUMO, as they leave
    its slope -- the record keeping what the weights give.  A degenerate
    pair a mode splits as ``-/+ g|Q|``: the weights give each a shift of
    ``-/+ g sqrt(3) sigma / 3`` at three nodes, the upper level's true
    average ``g <|Q|> = g sigma sqrt(2/pi)``.  THE SILENT FAILURE: a split
    pair's index-ordered energies shown as the level's shift over the state,
    and the gap's beside it."""
    mode = h2_mode(4400.0)
    g = 0.02
    sigma = _sigma_codata(4400.0, 300.0)
    p = _probed(mode, lambda x: [-0.30 - g * abs(x), -0.30 + g * abs(x),
                                 0.05 + 0.01 * x], homo=1)
    assert p.marks == ["degenerate", "degenerate", None]
    assert p.shift_eh[:2] == [None, None] and p.average_eh[:2] == [None, None]
    assert p.gap_shift_eh is None
    assert p.shift_eh[2] == pytest.approx(0.0, abs=1e-15)
    weights_give = g * math.sqrt(3) * sigma / 3
    assert p.record["shift_eh"][1] == pytest.approx(weights_give, rel=1e-6)
    assert p.record["shift_eh"][1] < g * sigma * math.sqrt(2 / math.pi)
    reordered = _probed(mode, lambda x: [-0.50 + 0.01 * x,
                                         -0.30 + 0.01 * x ** 2,
                                         0.05 + 0.02 * x ** 2],
                        matches=[[0, 1, 2], [0, 2, 1], [0, 1, 2]], homo=1)
    assert reordered.marks == [None, "reordered", "reordered"]
    assert reordered.gap_shift_eh is None
    assert reordered.shift_eh == [pytest.approx(0.0, abs=1e-15), None, None]


def test_an_imaginary_mode_is_probed_at_the_width_its_magnitude_gives():
    """`engines/vibration-record.md` § 4: an imaginary mode the selection includes is probed at
    the width ``|omega|`` gives, said; its slope is stated, and its
    coupling, Huang-Rhys factor and harmonicity are null -- it has no
    harmonic width or energy; set at a measured frequency
    (`Mode.with_frequency`), its views still take the run's own frequency,
    the one the nodes were placed by -- its sign and its width.  THE SILENT
    FAILURES: a coupling of a mode with no zero-point amplitude, or the
    mode dropped; a probe's coupling taken at a frequency its nodes were
    not placed by."""
    imaginary = _imaginary_h2()
    p = _probed(imaginary, lambda x: [0.1 + 0.02 * x, 0.3 - 0.01 * x],
                scf_of=lambda x: -1.0 + x ** 2)
    q_real, _ = V.probe_rule(120.0, V.probe_state(300.0), 3)
    np.testing.assert_allclose(p.q_amu12_ang, q_real, rtol=1e-12)
    assert p.slope_eh_per_amu12_ang[0] == pytest.approx(0.02, rel=1e-9)
    assert p.coupling_eh == [None, None] and p.huang_rhys == [None, None]
    assert p.harmonicity is None
    assert any("imaginary" in s for s in p.said), p.said
    # ITS FREQUENCY IN THE UNITS TABLE'S SPELLING (`units.UNIT_ON_A_PAGE`)
    assert any("(-120.0 cm⁻¹): probed at the width" in s for s in p.said), \
        p.said
    # AT A MEASURED FREQUENCY the run's nodes stay the run's: the views
    # take the result's own frequency, its sign and its width (`engines/vibration-record.md`
    # § 4) -- a real mode's coupling at its own Q_zp, an imaginary one
    # still imaginary.
    measured = replace(imaginary, probe_record=p.record).with_frequency(500.0)
    assert measured.probe.coupling_eh == [None, None]
    assert measured.probe.harmonicity is None
    real = _probed(h2_mode(4400.0), lambda x: [0.1 + 0.02 * x, 0.3])
    moved = replace(h2_mode(4400.0), probe_record=real.record).with_frequency(
        4000.0).probe
    assert moved.coupling_eh[0] == pytest.approx(0.02 * q_zp_codata(4400.0),
                                                 rel=1e-6)
    assert moved.huang_rhys[0] == pytest.approx(real.huang_rhys[0],
                                                rel=1e-12)


def test_the_probe_re_weighted_to_another_temperature():
    """`engines/vibration-record.md` § 4 and § 9, item 6: the node energies re-weighted for the
    thermal state at another temperature by the toolkit's rule for frames
    placed elsewhere -- three nodes reproduce its ``<Q^2>``, so a quadratic
    response's average is ``a0 + a2 sigma(T)^2`` exactly -- saying the share
    of its motion beyond the outer nodes and that three are blind to its
    shape -- in the nodes' words, never a frame set's.  THE SILENT FAILURE:
    the record's 300 K average shown as 600 K's, or a hotter state's reach
    past the nodes left unsaid."""
    mode = _model_vibration().mode(2)
    p = _probed(mode, lambda x: [0.2 + 0.05 * x + 0.3 * x ** 2, 0.4])
    hot = p.at(temperature_k=600.0)
    sigma = _sigma_codata(700.0, 600.0)
    assert hot.temperature_k == 600.0
    assert hot.average_eh[0] == pytest.approx(0.2 + 0.3 * sigma ** 2,
                                              rel=1e-6)
    assert float(np.dot(hot.weights, np.asarray(hot.q_amu12_ang) ** 2)) == \
        pytest.approx(sigma ** 2, rel=1e-6)
    said = " ".join(hot.said)
    assert "beyond the outermost nodes" in said, said
    assert "three nodes carry only the curvature" in said, said
    assert "blind to the state's shape" in said, said
    assert "frame" not in said, said
    assert p.at(temperature_k=300.0).average_eh == pytest.approx(
        p.average_eh, rel=1e-9)


def test_the_probes_outer_nodes_move_an_atom_as_a_frame_sets_do():
    """`engines/vibration-record.md` § 4; `engines/vibration-frames.md` § 4: the largest atom
    move at the outer nodes is the outermost move's one formula,
    ``|q_out| max_A |L_A|`` (`vibration.outermost_move_ang`) -- three nodes
    ``sqrt(3) sigma(T)`` times the largest atom's row, the row of the atom
    that moves most (`vibration.most_moving_atom`), the same number a frame
    set of the mode's thermal state states -- said in its one sentence.
    THE SILENT FAILURE: a soft mode's push past a bond length left
    unsaid."""
    mode = _model_vibration().mode(1)
    p = _probed(mode, lambda x: [0.2, 0.4])
    row = np.linalg.norm(mode.eigenvector_canonical_over_atoms_per_amu12,
                         axis=1).max()
    assert p.largest_move_ang == pytest.approx(
        math.sqrt(3) * _sigma_codata(120.0, 300.0) * row, rel=1e-6)
    assert p.largest_move_ang == pytest.approx(
        mode.bind(states.thermal(temperature_k=300.0)).outermost_move(3),
        rel=1e-12)
    rows = mode.eigenvector_canonical_over_atoms_per_amu12
    assert V.outermost_move_ang(p.q_amu12_ang, rows) == pytest.approx(
        math.sqrt(3) * _sigma_codata(120.0, 300.0) * row, rel=1e-6)
    # THE OUTERMOST, whichever side: coordinates a person places unevenly
    assert V.outermost_move_ang([0.0, 0.1, -0.3], rows) == pytest.approx(
        0.3 * row, rel=1e-15)
    assert V.outer_nodes_words(p.largest_move_ang) in p.said
    assert (f"the outer nodes move an atom by at most "
            f"{math.sqrt(3) * _sigma_codata(120.0, 300.0) * row:.4f} Å"
            in p.said), p.said
    lengths = np.linalg.norm(rows, axis=1)
    assert lengths[V.most_moving_atom(rows)] == lengths.max()


def test_a_node_whose_scf_failed_leaves_every_number_across_the_nodes_null():
    """`engines/vibration-record.md` § 4: a node whose SCF did not converge is recorded with its
    rows null, and every number across the nodes -- the average and the
    shift among them -- is null beside it, the node said.  THE SILENT
    FAILURE: an average over two nodes of three read as the state's."""
    p = _probed(h2_mode(4400.0), lambda x: [0.1 + 0.02 * x, 0.3],
                failed=(2,))
    assert p.average_eh == [None, None] and p.shift_eh == [None, None]
    assert p.slope_eh_per_amu12_ang == [None, None]
    assert p.harmonicity is None
    assert any("node 3 of 3" in s for s in p.said), p.said


# --------------------------------------------------------------------- #
#  What a straight line does to each bond (`engines/vibration-frames.md` #
#  § 4.1; science § 2b.6)                                                #
# --------------------------------------------------------------------- #

def _hydroxyl(record_temperature_k=300.0) -> V.Vibration:
    """A hydroxyl hydrogen free on a held oxygen, its three modes its own
    moves along x, y and z (`support.model_vibration.model_hydroxyl`):
    every number of the bond check known on paper."""
    from support.model_vibration import model_hydroxyl
    return model_hydroxyl(record_temperature_k)


def _oh_length() -> float:
    from support.model_vibration import HYDROXYL_POSITIONS
    return float(np.linalg.norm(np.subtract(HYDROXYL_POSITIONS[2],
                                            HYDROXYL_POSITIONS[1])))


def _oh_width() -> float:
    """The O-H bond's zero-point width from CODATA: only the stretch moves
    it to first order, the hydrogen by ``Q / sqrt(m_H)`` along it, so
    ``w = Q_zp(stretch) / sqrt(m_H)`` (science § 2b.6)."""
    from support.model_vibration import HYDROXYL_STRETCH_CM1
    return q_zp_codata(HYDROXYL_STRETCH_CM1) / math.sqrt(M_H)


#: EACH MODE'S SPLIT OF THE O-H BOND'S CHANGE, on paper (science § 2b.6):
#: the hydrogen moved ``d = Q / sqrt(m_H)`` along the bond lengthens it by
#: ``d``, all first order; moved across it, by ``sqrt(r^2 + d^2) - r``, none
#: first order -- each ``(first-order part, change)`` of ``(r, d)``.
_SPLITS = {
    "the stretch": (3, lambda r, d: (d, d)),
    "a turn": (1, lambda r, d: (0.0, math.hypot(r, d) - r)),
    "the other turn": (2, lambda r, d: (0.0, math.hypot(r, d) - r)),
}


@pytest.mark.parametrize("case", list(_SPLITS))
def test_a_straight_line_across_a_bond_splits_its_change(case):
    """`engines/vibration-frames.md` § 4.1, science § 2b.6: a bond's change
    at a coordinate is split into its first-order part ``b Q`` and the
    straight-line stretch -- a stretch's change all first order, its
    straight-line stretch 0; a turn's first-order part 0 and its straight-line
    stretch ``sqrt(r^2 + d^2) - r``,
    ``d^2 / 2r`` to its next order -- every bond a mode can move, the one
    to a held atom among them, and none between two held atoms.  THE
    SILENT FAILURE: a straight-line stretch read as the mode's own
    motion, or a held atom's bond left unchecked."""
    v = _hydroxyl()
    # THE BONDS a mode can move: O-H, the oxygen held; C-O, both held,
    # never moves and is left out.
    assert v.bonds == ((1, 2),)
    k, expect = _SPLITS[case]
    m = v.mode(k)
    r = _oh_length()
    q = np.array([0.0, 0.3, -0.3, 0.6])
    d = q / math.sqrt(M_H)
    rate = 1.0 / math.sqrt(M_H) if k == 3 else 0.0
    assert m.bond_change_per_q_per_amu12 == pytest.approx([rate], abs=1e-15)
    bs = m.bond_stretches(q)
    assert bs.atoms == ((1, 2),) and bs.elements == (("O", "H"),)
    assert bs.length_ang == pytest.approx([r], rel=1e-15)
    for f, dd in enumerate(d):
        first, change = expect(r, dd)
        assert bs.first_order_ang[f, 0] == pytest.approx(first, abs=1e-12)
        assert bs.change_ang[f, 0] == pytest.approx(change, abs=1e-12)
        assert bs.straight_line_stretch_ang[f, 0] == pytest.approx(change - first, abs=1e-12)
        if k != 3:
            # THE EXPANSION'S SECOND ORDER, d^2 / 2r, to its next term,
            # d^4 / 8 r^3.
            assert bs.straight_line_stretch_ang[f, 0] == pytest.approx(
                dd * dd / (2.0 * r), abs=dd ** 4 / (8.0 * r ** 3) + 1e-15)


def test_a_bonds_zero_point_width_is_its_first_order_spread_at_rest():
    """Science § 2b.6: a bond's own zero-point width is ``sqrt(sum_k s_k^2
    Q_zp,k^2)`` over every real mode -- for the hydroxyl's O-H, which only
    the stretch moves to first order, ``Q_zp(stretch) / sqrt(m_H)`` from
    CODATA, whatever the temperature.  THE SILENT FAILURE: a straight-line
    stretch read against another number than the bond's own spread at
    rest."""
    for t in (0.0, 300.0, 3000.0):
        assert _hydroxyl(t).bond_zero_point_widths_ang == pytest.approx(
            [_oh_width()], rel=1e-8)


#: THE SENTENCE, BY THE STATE (science § 2b.6): the 400 cm-1 turn's three
#: frames at 300 K push the hydrogen 0.41 Å across the bond, its stretch
#: beyond the bond's width; at 0 K 0.35 Å, within it.
_SAID = {"300 K": (300.0, True), "0 K": (0.0, False)}


@pytest.mark.parametrize("case", list(_SAID))
def test_the_bond_check_says_where_the_straight_line_stretch_passes_the_bonds_width(
        case):
    """`engines/vibration-frames.md` § 4.1: a mode's own frames state each
    bond's straight-line stretch against its zero-point width in one line
    -- the bond, the stretch, the width, the frame -- and where it exceeds
    the width, the sentence that the frames leave the harmonic picture
    there; said, never refused.  On the turn's thermal frames: the outer
    frame at ``sqrt(3) sigma(T)``, the hydrogen ``d = sqrt(3) sigma /
    sqrt(m_H)`` across the bond, the stretch ``sqrt(r^2 + d^2) - r``,
    CODATA's.
    THE SILENT FAILURE: 2.88.0's methanol -- frames stretching a bond far
    past the molecule's own motion of it while every check held."""
    from support.model_vibration import HYDROXYL_TURNS_CM1
    temperature, beyond = _SAID[case]
    f = _hydroxyl().mode(1).bind(
        states.thermal(temperature_k=temperature)).frames(3)
    r, width = _oh_length(), _oh_width()
    # THE TURN'S SPREAD at the state's temperature, CODATA's: at 0 K its
    # zero-point amplitude, no quanta (science § 2a).
    sigma = (q_zp_codata(HYDROXYL_TURNS_CM1[0]) if temperature == 0.0
             else _sigma_codata(HYDROXYL_TURNS_CM1[0], temperature))
    d = math.sqrt(3.0) * sigma / math.sqrt(M_H)
    stretch = math.hypot(r, d) - r
    assert (stretch > width) is beyond          # the case's premise, on paper
    bs = f.bond_stretches
    assert bs.straight_line_stretch_ang[1, 0] == pytest.approx(stretch, rel=1e-6)
    assert bs.straight_line_stretch_ang[2, 0] == pytest.approx(stretch, rel=1e-6)
    assert bs.zero_point_width_ang == pytest.approx([width], rel=1e-8)
    assert bs.beyond is beyond
    line = f.said[-1]
    assert line.startswith(
        f"the straight-line move of mode 1 stretches O–H (atom indices 1 "
        f"(O), 2 (H)) by {stretch:.4f} Å beyond its first-order change at "
        f"frame 2 of 3, {stretch / width:.2f} times that bond's zero-point "
        f"width ({width:.4f} Å)"), line
    assert ("leave the harmonic picture there" in line) is beyond, line
    assert bs.said == ((line,) if beyond else ())


def test_a_snapshots_straight_line_stretch_is_its_change_less_every_modes_first_order_part():
    """`engines/vibration-frames.md` § 3.3, § 4.1: at each snapshot a
    bond's straight-line stretch is its change less the first-order change
    every mode it
    moves gives it, ``sum_k s_k q_k`` -- on the hydroxyl, the stretch's
    ``q / sqrt(m_H)`` alone -- and the set says the largest against the
    bond's width, its frame named from 1.  THE SILENT FAILURE: a snapshot's
    stretch counted against one mode, or the worst frame misnamed."""
    v = _hydroxyl()
    snaps = v.motion(states.thermal(temperature_k=300.0)).sample(
        8, seed=20261128, antithetic=False)
    p = snaps.positions_ang
    change = np.linalg.norm(p[:, 2] - p[:, 1], axis=1) - _oh_length()
    stretch = list(snaps.mode_index_1based).index(3)
    first = snaps.q_amu12_ang[:, stretch] / math.sqrt(M_H)
    bs = snaps.bond_stretches
    np.testing.assert_allclose(bs.change_ang[:, 0], change, rtol=0,
                               atol=1e-12)
    np.testing.assert_allclose(bs.first_order_ang[:, 0], first, rtol=0,
                               atol=1e-12)
    np.testing.assert_allclose(bs.straight_line_stretch_ang[:, 0], change - first, rtol=0,
                               atol=1e-12)
    i = int(np.argmax(np.abs(change - first)))
    assert (f"by {abs(change[i] - first[i]):.4f} Å beyond its first-order "
            f"change at frame {i + 1} of 9") in snaps.said[-1], snaps.said


def test_the_probes_outer_nodes_state_each_bonds_straight_line_stretch():
    """`engines/vibration-record.md` § 4: the probe states each bond's
    straight-line stretch at its outer nodes, and in its ``said`` the line
    --
    the sentence where it exceeds the bond's width: on the hydroxyl's turn
    probed at 300 K, three nodes, ``sqrt(r^2 + d^2) - r`` beyond the O-H
    width, its first-order part 0.  THE SILENT FAILURE: a probe's orbitals
    read at a node whose bond the straight line stretched past the
    molecule's own motion of it, unsaid."""
    from support.model_vibration import HYDROXYL_TURNS_CM1
    p = _probed(_hydroxyl().mode(1), lambda x: [0.2, 0.4])
    r, width = _oh_length(), _oh_width()
    d = math.sqrt(3.0) * _sigma_codata(HYDROXYL_TURNS_CM1[0],
                                       300.0) / math.sqrt(M_H)
    stretch = math.hypot(r, d) - r
    assert stretch > width                      # the case's premise, on paper
    assert p.outer_straight_line_stretch_ang == pytest.approx([stretch], rel=1e-6)
    np.testing.assert_allclose(p.bond_stretches.first_order_ang[:, 0], 0.0,
                               rtol=0, atol=1e-15)
    assert any(s.startswith(f"the straight-line move of mode 1 stretches O–H "
                            f"(atom indices 1 (O), 2 (H)) by {stretch:.4f} Å "
                            f"beyond its first-order change at node 2 of 3, "
                            f"{stretch / width:.2f} times that bond's zero-point "
                            f"width ({width:.4f} Å)")
               and s.endswith("leave the harmonic picture there, "
                              "in 2 of 3 nodes")
               for s in p.said), p.said


@pytest.mark.parametrize("count", V.OFFERED_NODES)
def test_a_pure_stretchs_straight_line_stretch_is_zero_never_below(count):
    """Science § 2b.6: the straight-line stretch is never below zero --
    exactly, ``|s + Q dL| >= (s + Q dL) . e = r + b Q`` -- so a mode that
    moves a bond only along itself stretches it by nothing beyond its
    first-order change, at every frame and every node, in the numbers a
    person reads and the load door serves as in the words: on the
    hydroxyl's stretch, the hydrogen moved along O-H.  THE SILENT FAILURE:
    a rounding's ``-0`` (or ``-1e-16``) shown where the contract says the
    stretch is never below zero."""
    m = _hydroxyl().mode(3)
    frames = m.bind(states.thermal(temperature_k=300.0)).frames(count)
    probe = _probed(m, lambda x: [0.2, 0.4], nodes=count)
    for numbers in (frames.bond_stretches.straight_line_stretch_ang,
                    probe.bond_stretches.straight_line_stretch_ang,
                    probe.outer_straight_line_stretch_ang):
        stretch = np.asarray(numbers, dtype=float)
        assert np.all(stretch >= 0.0), stretch
        assert not np.any(np.signbit(stretch)), stretch
        np.testing.assert_allclose(stretch, 0.0, rtol=0, atol=1e-12)


#: A BOND ACROSS THE CELL'S BOUNDARY, BY THE AXIS'S KIND (`engines/vibration.md`
#: § 5.10 ①; `model/structure-periodicity.md` § 2): along a periodic or a
#: transport axis the neighbouring cell holds the bonded neighbour, found by
#: its nearest image; along an isolated one it is a copy of the box, and no
#: bond.
_ACROSS = {
    "periodic along x": (("periodic", "isolated", "isolated"), True),
    "transport along x": (("transport", "isolated", "isolated"), True),
    "isolated along x": (("isolated", "isolated", "isolated"), False),
}


@pytest.mark.parametrize("case", list(_ACROSS))
def test_a_bond_across_the_cells_boundary_is_found_by_its_nearest_image(case):
    """`engines/vibration.md` § 5.10 ①: a free atom bonded to a neighbour
    across the cell's boundary along an axis the calculation repeats is
    found by its nearest image, and the bond's vector -- its direction and
    the length its change is measured from -- is that image's: on the
    hydroxyl whose O-H crosses a 10 Å cell along x, the bond reaches the
    hydrogen's image one cell along x, 0.971 Å away, the stretch's change
    all first order and the turn's straight-line stretch ``sqrt(r^2 + d^2)
    - r``; the same
    geometry with that axis isolated finds no such bond.  THE SILENT
    FAILURE: a slab's or a junction's free atom bonded across the boundary
    left out of the check, or read against the 9 Å between the two in the
    cell."""
    from support.model_vibration import ACROSS_CELL_ANG, model_hydroxyl_across
    kinds, found = _ACROSS[case]
    v = model_hydroxyl_across(kinds)
    if not found:
        assert v.bonds == ()
        return
    assert v.bonds == ((0, 1),)
    assert v.bond_images_ang == pytest.approx(
        np.array([[ACROSS_CELL_ANG, 0.0, 0.0]]), abs=1e-12)
    r = _oh_length()
    q = np.array([0.3, -0.3])
    d = q / math.sqrt(M_H)
    turn = v.mode(1).bond_stretches(q)
    assert turn.length_ang == pytest.approx([r], rel=1e-12)
    np.testing.assert_allclose(turn.first_order_ang[:, 0], 0.0, rtol=0,
                               atol=1e-12)
    np.testing.assert_allclose(turn.straight_line_stretch_ang[:, 0], np.hypot(r, d) - r,
                               rtol=0, atol=1e-12)
    stretch = v.mode(3).bond_stretches(q)
    np.testing.assert_allclose(stretch.change_ang[:, 0], d, rtol=0,
                               atol=1e-12)
    np.testing.assert_allclose(stretch.straight_line_stretch_ang[:, 0], 0.0, rtol=0,
                               atol=1e-12)


def test_a_molecule_inside_a_periodic_cell_reaches_no_image():
    """`engines/vibration.md` § 5.10 ①, `model/chemistry.md` § 4: a bond's
    image is whole lattice steps -- a molecule whose bonds all lie inside a
    periodic cell, at positions with digits a pair's six decimals do not
    hold and in a skewed cell, reaches no image: every bond's translation
    exactly zero, and no bond said to cross the cell's boundary.  THE SILENT
    FAILURE: the fractional round trip's last-digit residue read as an
    image, every in-cell bond named across the boundary."""
    from dataclasses import replace
    from molbuilder.chemistry import bonds_of
    v = _model_vibration()
    cell = np.array([[10.0, 0.0, 0.0], [3.3, 9.1, 0.0], [1.7, 2.9, 11.3]])
    middle = np.array([0.5, 0.5, 0.5]) @ cell
    bonds = bonds_of(v.element_symbols, v.positions_ang + middle, cell=cell,
                     axis_kinds=("periodic",) * 3)
    assert [b[:2] for b in bonds] == [(0, 1), (0, 2)]
    assert all(b.image_ang == (0.0, 0.0, 0.0) for b in bonds), bonds
    inside = replace(v, bonds=bonds, bond_images_ang=None)
    words = inside.mode(1).bond_stretches([0.3, -0.3]).words
    assert "across" not in words, words


def test_the_line_names_the_bond_furthest_past_its_own_width():
    """`engines/vibration-frames.md` § 4.1: the line names the bond whose
    straight-line stretch is furthest past its own zero-point width, not the
    one stretched most in Å: on the model molecule's 700 cm-1 mode at
    1000 K, seven frames, C-H stretches more in Å and C-O further past its
    width -- the line names C-O and its ratio, each computed here from the
    frames' geometry and the widths from CODATA.  THE SILENT FAILURE: a
    long, soft bond's large-but-harmless stretch said while a stiff bond
    pushed past its own spread goes unsaid."""
    v = _model_vibration()
    f = v.mode(2).bind(states.thermal(temperature_k=1000.0)).frames(7)
    r0 = np.asarray(v.positions_ang)
    rows = {m.index_1based: m.eigenvector_canonical_over_atoms_per_amu12
            for m in v.modes}
    stretch, width = [], []
    for a, b in ((0, 1), (0, 2)):
        s0 = r0[a] - r0[b]
        r = float(np.linalg.norm(s0))
        e = s0 / r
        width.append(math.sqrt(sum(
            (float((rows[k][a] - rows[k][b]) @ e) * q_zp_codata(nu)) ** 2
            for k, nu in ((1, 120.0), (2, 700.0), (3, 1600.0)))))
        p = f.positions_ang
        change = np.linalg.norm(p[:, a] - p[:, b], axis=1) - r
        stretch.append(change - f.q_amu12_ang[:, 0]
                       * float((rows[2][a] - rows[2][b]) @ e))
    stretch = np.abs(np.array(stretch).T)
    ratio = stretch / np.array(width)
    # THE CASE'S PREMISE: C-H the larger in Å, C-O the further past its own.
    assert np.unravel_index(stretch.argmax(), stretch.shape)[1] == 0
    frame, bond = np.unravel_index(ratio.argmax(), ratio.shape)
    assert bond == 1
    words = f.bond_stretches.words
    assert "C–O (atom indices 0 (C), 2 (O))" in words, words
    assert f"{ratio[frame, bond]:.2f} times that bond's zero-point width" \
        in words, words


# --------------------------------------------------------------------- #
#  The modes at other masses -- an isotope (`engines/vibration.md`        #
#  `engines/vibration-record.md` § 6; science `normal-modes.md` § 3.2a)   #
# --------------------------------------------------------------------- #

#: H2's bond (`science/normal-modes.md` § 4b.2, SIESTA's measured .FC), N/m.
K_HH_SI = 41.713 * codata.e / 1e-20
_H2_AT = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.741]])


def _stretch_cm1(k_si: float, m_a: float, m_b) -> float:
    """A bond's harmonic wavenumber from CODATA, ``sqrt(k / mu) / 2 pi c``
    -- ``m_b`` ``None`` for a partner held still (``mu = m_a``)."""
    mu = m_a if m_b is None else m_a * m_b / (m_a + m_b)
    return math.sqrt(k_si / (mu * AMU_KG)) / (2 * math.pi * codata.c) / 100.0


#: H2 AND ITS ISOTOPOLOGUES, a row each (`science/normal-modes.md` § 3.2a's
#: worked example): the atom held, the masses given, and the stretch's
#: masses the closed form takes -- the free atom's alone where its partner
#: is held still.
_ISOTOPES = {
    "HD from H2": ((), {1: M_D}, (M_H, M_D)),
    "D2 from H2": ((), {0: M_D, 1: M_D}, (M_D, M_D)),
    "the free atom of a held H2 made a D": ((0,), {1: M_D}, (M_D, None)),
}


@pytest.mark.parametrize("row", list(_ISOTOPES))
def test_an_isotopes_stretch_is_the_two_body_problems_at_its_masses(row):
    """science `normal-modes.md` § 3.2a, `engines/vibration-record.md` § 6:
    SCIENCE.  H2's bond, its force constant unchanged, at the masses given:
    the stretch at ``sqrt(k / mu')`` from CODATA -- ``sqrt(mu / mu')`` of
    H2's (0.866161 HD, 0.707440 D2, the held one's ``sqrt(m_H / m_D)``) --
    ``Q_zp`` at the new frequency, each free atom's share of the motion the
    OTHER's mass over the pair's (the light atom moves more), the pattern
    normalised at the new masses, and the masses said.  THE SILENT FAILURES:
    the run's own modes re-weighted rather than diagonalised again -- the
    whole-body motions' complement left in the old masses' metric, HD's
    centre of mass moving -- and a mass not applied to the block."""
    held, given, (m_a, m_b) = _ISOTOPES[row]
    v = model_springs(_H2_AT, [(0, 1, K_HH_SI)], [M_H, M_H], held)
    iso = v.with_masses(given)
    assert len(iso.modes) == len(v.modes) == 1
    m = iso.mode(1)
    nu = _stretch_cm1(K_HH_SI, m_a, m_b)
    assert m.frequency_cm1 == pytest.approx(nu, rel=1e-7)
    assert m.zero_point_amplitude_amu12_ang == pytest.approx(
        q_zp_codata(nu), rel=1e-7)
    if m_b is not None:
        assert m.motion_share == pytest.approx(
            [m_b / (m_a + m_b), m_a / (m_a + m_b)], rel=1e-9)
    rows = m.eigenvector_canonical_per_amu12
    free_masses = iso.masses_amu[list(iso.free_atom_idxs)]
    assert float(np.sum(free_masses[:, None] * rows ** 2)) == pytest.approx(
        1.0, rel=1e-12)
    assert iso.masses_given_amu == given
    assert iso.mass_source == "standard atomic weights but " + ", ".join(
        f"atom index {i} (H) {M_D!r} amu" for i in sorted(given))


def test_a_held_atoms_mass_enters_no_mode():
    """`engines/vibration-record.md` § 6, science `normal-modes.md` § 3.2a
    consequence 2: the partial Hessian holds a held atom still, so its mass
    is in no mode -- H2 held at atom 0, atom 0 made a D: every mode the
    vibration's own, exactly, its masses and their words saying the D.
    THE SILENT FAILURE: a held atom's mass weighting the block, its
    deuteration moving a frequency a held atom cannot move."""
    v = model_springs(_H2_AT, [(0, 1, K_HH_SI)], [M_H, M_H], held=(0,))
    iso = v.with_masses({0: M_D})
    assert [m.frequency_cm1 for m in iso.modes] == [
        m.frequency_cm1 for m in v.modes]
    assert np.array_equal(iso.mode(1).eigenvector_canonical_per_amu12,
                          v.mode(1).eigenvector_canonical_per_amu12)
    assert list(iso.masses_amu) == [M_D, M_H]
    assert iso.mass_source == f"standard atomic weights but atom index 0 " \
                              f"(H) {M_D!r} amu"


def test_every_free_mass_times_one_factor_divides_every_frequency_by_its_root():
    """science `normal-modes.md` § 3.2a consequence 3: ``M' = s M`` gives
    ``D' = D / s`` over the same complement -- every frequency and every
    pattern over ``sqrt(s)``; a water of three springs, every mass times
    2.5, at the vibration's frequency scale kept (0.96, each mode's
    harmonic frequency beside it).  THE SILENT FAILURE: the scale dropped
    at other masses, or applied twice."""
    v = springs_water()
    s = 2.5
    iso = v.with_frequency_scale(0.96).with_masses(
        {i: s * m for i, m in enumerate(SPRINGS_WATER_MASSES)})
    for m, m0 in zip(iso.modes, v.modes):
        assert m.result_frequency_cm1 == pytest.approx(
            m0.frequency_cm1 / math.sqrt(s), rel=1e-9)
        assert m.frequency_cm1 == pytest.approx(
            0.96 * m0.frequency_cm1 / math.sqrt(s), rel=1e-9)
        a, b = (m.eigenvector_canonical_per_amu12,
                m0.eigenvector_canonical_per_amu12 / math.sqrt(s))
        assert min(np.abs(a - b).max(), np.abs(a + b).max()) < 1e-9


def _principal_moments(masses, positions) -> np.ndarray:
    m = np.asarray(masses, dtype=float)
    x = positions - (m[:, None] * positions).sum(0) / m.sum()
    return np.linalg.eigvalsh(sum(
        mi * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
        for mi, r in zip(m, x)))


@pytest.mark.parametrize("masses", [
    [15.999, M_D, M_D],                  # D2O
    [15.999, M_H, M_D],                  # HOD
], ids=["D2O", "HOD"])
def test_an_isotopologues_frequencies_keep_the_teller_redlich_product_rule(
        masses):
    """science `normal-modes.md` § 3.2a consequence 1: SCIENCE.  A free
    molecule's isotopologue -- its force constants the same -- holds the
    Teller-Redlich product rule, ``prod nu'^2 / prod nu^2 = prod_A (m_A /
    m'_A)^3 (M' / M)^3 I'_1 I'_2 I'_3 / (I_1 I_2 I_3)``, exactly for a
    Hessian a slide or a turn leaves unchanged (a water of three springs at
    rest).  THE SILENT FAILURE: the whole-body motions' complement kept in
    the old masses' metric -- HOD's centre of mass and its turns moving --
    which no single frequency shows."""
    v = springs_water()
    iso = v.with_masses(dict(enumerate(masses)))
    ratio = np.prod([(a.frequency_cm1 / b.frequency_cm1) ** 2
                     for a, b in zip(iso.modes, v.modes)])
    m, mp = np.asarray(SPRINGS_WATER_MASSES), np.asarray(masses)
    rule = (np.prod((m / mp) ** 3) * (mp.sum() / m.sum()) ** 3
            * np.prod(_principal_moments(mp, np.asarray(SPRINGS_WATER_POSITIONS)))
            / np.prod(_principal_moments(m, np.asarray(SPRINGS_WATER_POSITIONS))))
    assert ratio == pytest.approx(rule, rel=1e-10)


#: WHAT `with_masses` REFUSES BY NAME, a row each (`engines/vibration-record.md`
#: § 6): the masses given H2, and the words.
_REFUSED_MASSES = {
    "masses that are no mapping": (
        [1.008, 2.014], "masses are a mapping {atom index from 0: mass in "
                        "amu} -- not [1.008, 2.014]"),
    "a mass that is no number": (
        {0: "D"}, "a mass is one positive number, in amu -- not 'D' for "
                  "atom index 0 (H)"),
    "a mass that is a truth value": (
        {1: True}, "a mass is one positive number, in amu -- not True for "
                   "atom index 1 (H)"),
    "an index that is no whole number": (
        {-1: M_D}, "an atom's index is a whole number, 0 or more; got -1"),
    "an index outside the atoms": (
        {2: M_D}, "an atom's index is at most 1, the vibration's last atom "
                  "in the user's order; got 2"),
}


@pytest.mark.parametrize("row", list(_REFUSED_MASSES))
def test_masses_that_are_not_the_vibrations_are_refused_by_name(row):
    """`engines/vibration-record.md` § 6: masses that are no mapping, an
    index that is no atom of the vibration -- no whole number, or past the
    last atom -- and a mass that is not one positive number are refused by
    name, the atom spelled as every message spells one: never a list read
    as masses in the atoms' order, a mass read as a text's, nor an index
    counted from the end or set past the atoms.  THE SILENT FAILURE: an
    atom that is not the vibration's taken, its mass on another atom or the
    call dying of an index error."""
    given, words = _REFUSED_MASSES[row]
    v = model_springs(_H2_AT, [(0, 1, K_HH_SI)], [M_H, M_H])
    with pytest.raises(ValueError) as refused:
        v.with_masses(given)
    assert str(refused.value) == words


def test_a_vibration_with_no_force_constants_gives_no_isotope_but_a_held_ones():
    """`engines/vibration-record.md` § 6: a vibration built by hand that
    states no force constants refuses a free atom's other mass, by name, and
    keeps its modes, as they are, where only a held atom's mass changes: no
    mode depends on it; one stating no species labels, which the sets are
    read by, refuses it by name too.  THE SILENT FAILURE: a held atom's deuteration
    refused for a block no mode needs, or a free atom's taken from modes
    that cannot stand in for the block."""
    v = model_springs(_H2_AT, [(0, 1, K_HH_SI)], [M_H, M_H], held=(0,))
    by_hand = replace(v, hessian_eh_per_bohr2=None)
    kept = by_hand.with_masses({0: M_D})
    assert [m.frequency_cm1 for m in kept.modes] == [
        m.frequency_cm1 for m in v.modes]
    assert list(kept.masses_amu) == [M_D, M_H]
    with pytest.raises(ValueError) as refused:
        by_hand.with_masses({1: M_D})
    assert str(refused.value) == (
        "this vibration states no force constants (hessian_eh_per_bohr2): "
        "its modes cannot be diagonalised again")
    # ... AND ONE STATING NO LABELS, which the sets are read by, by name.
    with pytest.raises(ValueError) as refused:
        replace(v, species_labels=()).with_masses({1: M_D})
    assert str(refused.value) == (
        "this vibration states no species label per atom (species_labels): "
        "its degenerate sets cannot be read again")


def test_an_atom_given_its_own_mass_again_is_at_the_results_masses():
    """`engines/vibration-record.md` § 6: "at other masses" is one rule --
    a free atom's mass not the result's -- so an atom given the mass it has
    keeps every mode as it is, and an atom given its own mass again, the
    result's exactly, is not listed: a water
    of springs, a hydrogen given 1.008, and a hydrogen made deuterium and
    then hydrogen again -- the vibration at the result's masses, said
    *standard atomic weights*, its modes the result's (the second
    diagonalised again, the same within 10^-9), a scaled mode's frequency
    said beside the result's.  THE SILENT FAILURES: an atom given its own
    mass named in the words a set states, as if it were another isotope,
    and a frequency at the result's masses called the harmonic one at
    other masses."""
    v = springs_water()
    same = v.with_masses({1: M_H})
    assert same.masses_given_amu == {}
    assert same.mass_source == "standard atomic weights"
    assert [m.frequency_cm1 for m in same.modes] == [
        m.frequency_cm1 for m in v.modes]
    back = v.with_frequency_scale(0.96).with_masses({1: M_D}).with_masses(
        {1: M_H})
    assert back.masses_given_amu == {}
    assert back.mass_source == "standard atomic weights"
    assert list(back.result_masses_amu) == list(SPRINGS_WATER_MASSES)
    assert [m.result_frequency_cm1 for m in back.modes] == pytest.approx(
        [m.frequency_cm1 for m in v.modes], rel=1e-9)
    words = back.motion(states.thermal(temperature_k=300.0)).with_mode(
        3, states.level(1)).set_apart_modes
    assert "the result's" in words, words
    assert "at the vibration's masses" not in words, words


def test_a_result_with_no_modes_yet_gives_no_other_masses():
    """`engines/vibration-record.md` § 6: a result that holds no modes yet
    -- a run between its first write and its force constants, or stopped
    before them -- refuses other masses in words of its own, never the
    "written before 2.91.0" words its empty block would give: a water of
    springs with its modes and force constants taken away, as such a
    result's vibration holds them.  THE SILENT FAILURE: a person told to run
    again a vibration that is still running, its result as new as the
    molbuilder reading it."""
    still = replace(springs_water(), modes=(), hessian_eh_per_bohr2=None)
    with pytest.raises(ValueError) as refused:
        still.with_masses({1: M_D})
    assert str(refused.value) == (
        "the result holds no modes yet -- its vibration is still running, "
        "or stopped before its force constants")


def test_two_calls_at_other_masses_compound():
    """`engines/vibration-record.md` § 6: every atom not named keeps the
    mass it has -- an earlier call's among them -- so two calls compound as
    two scales do: a water of springs, one hydrogen deuterium and then the
    other, is D2O, both atoms in its masses and their words.  THE SILENT
    FAILURE: the second call starting again from the result's masses, the
    first deuterium dropped while the words still name it."""
    v = springs_water()
    twice = v.with_masses({1: M_D}).with_masses({2: M_D})
    once = v.with_masses({1: M_D, 2: M_D})
    assert twice.masses_given_amu == {1: M_D, 2: M_D}
    assert list(twice.masses_amu) == [15.999, M_D, M_D]
    assert twice.mass_source == (
        f"standard atomic weights but atom index 1 (H) {M_D!r} amu, atom "
        f"index 2 (H) {M_D!r} amu")
    assert [m.frequency_cm1 for m in twice.modes] == pytest.approx(
        [m.frequency_cm1 for m in once.modes], rel=1e-12)
