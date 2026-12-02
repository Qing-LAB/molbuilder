"""What a mode's temperature means, by the contract's own tables
(`science/vibrational-averaging.md` § 2, § 5; `web/spectra.md` § 4.3):
mathematics with an answer on paper, on the numbers the tables name.  What the
load door serves of it is asked of a real run's result in
`tests/test_spectrum_results_e2e.py`.
"""
from __future__ import annotations

import pytest

from molbuilder.postprocess import states
from molbuilder.oscillator import thermal_spread_amu12_ang
from molbuilder.vibration_frames import readout


def _the_carried_methanols_c_o_stretch(tree):
    """Mode 3 of the carried methanol, the C-O stretch -- the example of
    `science/vibrational-averaging.md` § 5 (1107.9 cm-1, its largest row
    0.2676 amu^-1/2) -- read from the result the run wrote, through
    `postprocess.vibration`, the run copied into the projects tree ``tree``
    as the example notebook copies it (`process/testing.md` § 6, the
    carried runs)."""
    from molbuilder.postprocess import vibration
    from support.real_runs import carried
    return vibration(carried(tree, "methanol") / "01_freq" / "run-0"
                     / "methanol.spectra.json").mode(3)


@pytest.mark.parametrize("wavenumber, at_298_k, at_500_k", [
    (3000.0, 1.00, 1.00),
    (1600.0, 1.00, 1.01),
    (1000.0, 1.01, 1.06),
    (500.0, 1.09, 1.27),
    (300.0, 1.27, 1.57),
    (100.0, 2.05, 2.65),
    (50.0, 2.89, 3.73),
])
def test_a_soft_mode_swings_past_its_zero_point_and_a_stiff_one_does_not(
        wavenumber, at_298_k, at_500_k):
    """`science/vibrational-averaging.md` § 2, the table of a mode's spread
    against its zero-point amplitude at 298 K and 500 K, to the digits it
    prints: a 50 cm-1 torsion 2.89 times its zero-point at 298 K, a
    3000 cm-1 stretch 1.00 at both.  The silent failure: a thermal size off
    by the coth's argument, which still reads as a plausible number of
    Angstrom."""
    for kelvin, factor in ((298.0, at_298_k), (500.0, at_500_k)):
        assert thermal_spread_amu12_ang(1.0, wavenumber, kelvin) \
            == pytest.approx(factor, abs=0.005)


@pytest.mark.parametrize("kelvin, quanta, spread, moves", [
    (4, 0.0, 1.000, (0.057, 0.094, 0.124)),
    (77, 0.0, 1.000, (0.057, 0.094, 0.124)),
    (300, 0.005, 1.005, (0.057, 0.095, 0.124)),
    (1000, 0.25, 1.23, (0.070, 0.116, 0.152)),
    (1451, 0.5, 1.41, (0.081, 0.133, 0.175)),
    (2300, 1.0, 1.73, (0.099, 0.163, 0.214)),
])
def test_what_a_temperature_means_for_a_mode_is_the_contracts_table(
        kelvin, quanta, spread, moves, isolated_projects_root):
    """`web/spectra.md` § 4.3: at a frame set's temperature, a mode's mean
    number of quanta, its spread and the outermost frames' largest atom move
    for three, five and seven frames -- the motion toolkit's readout of the
    mode bound to the thermal chain at it (`vibration_frames.readout`),
    which the load door serves.  A row of the contract's own example
    (`science/vibrational-averaging.md` § 5, the carried methanol's C-O
    stretch), to the digits the table prints.  The silent failure: a dialog
    whose numbers are not the frames the doors write -- another rule's node,
    a spread without the temperature."""
    said = readout(_the_carried_methanols_c_o_stretch(isolated_projects_root),
                   states.thermal(temperature_k=kelvin))
    assert said["mean_quanta"] == pytest.approx(quanta, abs=0.005)
    assert said["spread_over_zero_point"] == pytest.approx(
        spread, abs=0.0005 if spread < 1.01 else 0.005)
    assert [said["outermost_move_ang"][n] for n in ("3", "5", "7")] \
        == pytest.approx(list(moves), abs=0.0005)
