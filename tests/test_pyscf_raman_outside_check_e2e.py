"""PySCF's Raman activities held to an outside check: the polarizability at
two geometries pushed along a mode, their central difference against the
script's projected derivative (`engines/vibration.md` § 4.6, *The outside
check of the Raman activities*; the user, 2026-11-29: "Keep the
polarizability (Recommended)").

The shared free water (`support.real_runs.water`, B3LYP/def2-SVP, Raman on)
states its static polarizability at its own geometry; four more water
vibrations, made on the road, each state theirs at the shared run's water
pushed +-dQ along one of its two stretches -- dQ moving the stretch's
most-moving atom 0.0212 Angstrom, SIESTA's force-constant step
(`vibration.q_for_largest_move`), the geometry by `postprocess.vibration`'s
`displaced` -- each stated relaxed, the oxygen and the first hydrogen held,
so its own Hessian and sweep are one atom's.  Placzek's 45 a'^2 + 7 gamma'^2
of [alpha(+dQ) - alpha(-dQ)] / 2dQ, the test's own arithmetic, against the
shared run's stored activity of the stretch: within 3 % -- the central
differences' curve terms below 1e-3, the SCF's convergence (about
sqrt(conv_tol) of alpha) under 1 % in an activity at the sweep's 0.005
Angstrom (the chapter's estimate).

MUTATION THIS MUST FAIL AGAINST: the projection doubled
(`vibration.projected_on_mode`), every activity four times its own -- which
passed every end-to-end test before this one (`fix34-review.md`).
"""
from __future__ import annotations

import numpy as np
import pytest

from support.real_runs import makes_a_real_run, water_vibration

#: How far the pushed geometries move each stretch's most-moving atom, Å --
#: SIESTA's force-constant step, 0.04 Bohr (`science/vibrational-optical-
#: response.md` § 3.2b).
PUSH_ANG = 0.04 * 0.529177210903


def _result_of(run):
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.sidecars.spectra import parse_spectra_json
    return parse_spectra_json(on_label_at(run.attempt("freq"), ROLE_SPECTRA))


def _stretches(vib):
    """The water's two stretches -- its two highest modes, above the bend."""
    return sorted(vib.modes, key=lambda m: m.frequency_cm1)[-2:]


@makes_a_real_run("module", "molbuilder-pySCF")
def pushed(real_water_vibration, tmp_path_factory):
    """``{(mode, side): (dq, run)}`` -- a water vibration at the shared run's
    water pushed by ``side * dq`` along each stretch, stated relaxed, Raman
    on, the oxygen and the first hydrogen held."""
    from molbuilder.postprocess import vibration
    from molbuilder.vibration import q_for_largest_move
    from support.road import WATER
    vib = vibration(real_water_vibration.attempt("freq"))
    out = {}
    for m in _stretches(vib):
        dq = q_for_largest_move(m.eigenvector_canonical_over_atoms_per_amu12,
                                PUSH_ANG)
        for side in (+1, -1):
            out[(m.index_1based, side)] = (dq, water_vibration(
                tmp_path_factory,
                f"pushed-{m.index_1based}-{'plus' if side > 0 else 'minus'}",
                structure={**WATER,
                           "positions": m.displaced(side * dq).tolist(),
                           "regions": {"frozen_atoms": [0, 1]}},
                settings={"already_relaxed": True, "compute_raman": True,
                          "compute_ir": False}))
    return out


def test_a_raman_run_states_the_polarizability_at_its_geometry(
        real_water_vibration, pushed):
    """THE POLARIZABILITY A PERSON READS (`engines/vibration.md` § 4.6,
    § 6.2): a PySCF Raman run states the static polarizability tensor at
    its own geometry, in Å³ -- its mean the chapter's measured 0.786 Å³,
    within 1e-3 Å³ (the three figures it is stated to, and the SCF's
    convergence, some 3e-5 of it), symmetric, its three principal values
    positive, as a closed-shell molecule's is -- and the mean of the two
    pushed waters' is the shared run's own to the central difference's
    curve, the same calculation at geometries symmetric about it.  THE
    SILENT FAILURE: a tensor in PySCF's Bohr³ (6.7 times too large: a mean
    of 5.30), or another geometry's."""
    alpha0 = _result_of(real_water_vibration).equilibrium_polarizability_ang3
    assert alpha0 is not None and alpha0.shape == (3, 3)
    assert np.trace(alpha0) / 3.0 == pytest.approx(0.786, abs=1e-3), alpha0
    np.testing.assert_allclose(alpha0, alpha0.T, atol=1e-6 * abs(alpha0).max())
    assert (np.linalg.eigvalsh(alpha0) > 0).all(), alpha0
    for (mode, side), (_dq, run) in pushed.items():
        if side == -1:
            continue
        plus = _result_of(run).equilibrium_polarizability_ang3
        minus = _result_of(pushed[(mode, -1)][1]).equilibrium_polarizability_ang3
        np.testing.assert_allclose((plus + minus) / 2, alpha0,
                                   atol=5e-3 * np.trace(alpha0) / 3)


def test_each_stretchs_activity_is_its_polarizabilitys_change_along_it(
        real_water_vibration, pushed):
    """THE OUTSIDE CHECK (`engines/vibration.md` § 4.6): each stretch's
    Raman activity, as the script stored it -- its Cartesian sweep projected
    on the mode, Placzek's formula, the unit factor -- against Placzek's
    45 a'^2 + 7 gamma'^2 of the central difference of PySCF's polarizability
    at the two pushed geometries, within 3 %.  THE SILENT FAILURE: an
    activity off by a factor on every mode -- the projection doubled, a step
    divided twice, the unit factor dropped -- which the ratios and orderings
    every other test reads cannot see."""
    stored = {m.index_1based: m.raman_activity_a4_amu
              for m in _result_of(real_water_vibration).modes}
    for (mode, side), (dq, run) in pushed.items():
        if side == -1:
            continue
        plus = _result_of(run).equilibrium_polarizability_ang3
        minus = _result_of(pushed[(mode, -1)][1]).equilibrium_polarizability_ang3
        d = (plus - minus) / (2.0 * dq)
        a = np.trace(d) / 3.0
        gamma2 = (0.5 * ((d[0, 0] - d[1, 1]) ** 2 + (d[1, 1] - d[2, 2]) ** 2
                         + (d[2, 2] - d[0, 0]) ** 2)
                  + 3.0 * (d[0, 1] ** 2 + d[1, 2] ** 2 + d[0, 2] ** 2))
        assert stored[mode] == pytest.approx(45.0 * a * a + 7.0 * gamma2,
                                             rel=0.03), (mode, stored)
