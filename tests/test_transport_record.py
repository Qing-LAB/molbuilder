"""The transport record's two pieces of science, asked at the API
(`engines/transport.md` § 2a.4, § 2a.10; `transport/record.py`): the
conductance read at E_F, and the low-bias current integrated from one T(E).

API-level by the science exception (`process/testing.md` § 3a): each
expectation is the contract's own number, never a code's output, on a T(E)
whose integral the contract states exactly.
"""
from __future__ import annotations

from molbuilder.transport.conductance import at_fermi
from molbuilder.transport.record import low_bias_iv


def test_conductance_needs_the_window_to_straddle_ef():
    """G = G0 · T(E_F) is read at E_F = 0 (§ 2a.4): a window that does not
    straddle it answers None, never an extrapolated number."""
    assert at_fermi([0.5, 1.0], [1.0, 1.0]) is None


def test_a_perfect_channels_low_bias_current_is_g0_times_v():
    """`engines/transport.md` § 2a.10: under the low-bias approximation the
    record's own I(V) is (2e/h) ∫ T(E, 0) [f_L − f_R] dE with μ = ±V/2.  For
    T ≡ 1 the integral is exactly eV at any temperature, so I = G0·V -- the
    Landauer result, which is the contract's expectation and no code's.  A
    voltage whose window plus the Fermi tails reaches past the slice's energy
    window is not integrated: None, with the reach named.  API-level by the
    science exception (testing.md § 3a): the integral is run here on
    T ≡ 1, whose answer the contract states.

    Silent without it: reading the code shows a valid call even where the
    numpy it calls has no such function -- `summarize task` crashed so on
    the road's first low-bias calculation (2026-10-08).
    """
    from molbuilder.constants import CONDUCTANCE_QUANTUM_S as G0
    from molbuilder.transport.energies import grid, spacing

    # THE ENERGIES TBTRANS WRITES for a window, and the spacing its deck
    # states -- each energy's weight in the integral.
    window = (-2.0, 2.0, 4000)
    e = grid(*window)
    volts = [0.0, 0.2, 0.4, -0.2, 3.9]
    got = low_bias_iv(e, [1.0] * len(e), volts, kt_ev=0.0259,
                      spacing_ev=spacing(window))
    # SIGNED: I = G0·V at a negative voltage too -- μ_L,R = ±V/2.
    for v, i in zip(volts[:4], got["current_a"]):
        assert abs(i - G0 * v) < 1e-3 * G0 * max(abs(v), 0.1), (v, i, G0 * v)
    # THE NOTE IS KEYED BY THE ROW, never by a spelling of the voltage.
    assert got["current_a"][4] is None and "is left out" in got["notes"]["4"]


def test_a_spin_polarized_points_transmission_is_its_two_channels_averaged():
    """`engines/transport-results.md` § 8: G = G0 · T(E_F), G0 = 2e²/h already
    counting both spins, so a spin-polarized point is read on (T↑ + T↓)/2
    -- G/G0 = 0.6 for a channel of 1 up and 0.2 down -- and an unpolarized
    one on its one channel as it is; a polarized point whose run wrote one
    channel only is not read at all.

    THE SILENT FAILURES: the down channel dropped (G of the up spin alone),
    or the two summed (G doubled) -- every spin-polarized junction's
    conductance and current wrong, the restricted e2e green."""
    import pytest
    from molbuilder.transport.conductance import at_fermi, per_spin_channel
    energies = [-0.1, 0.0, 0.1]
    t = per_spin_channel({"up": [1.0, 1.0, 1.0], "down": [0.2, 0.2, 0.2]},
                         "polarized")
    assert at_fermi(energies, t) == pytest.approx(0.6)
    assert per_spin_channel({"unpolarized": [0.3, 0.4, 0.5]},
                            "non-polarized") == [0.3, 0.4, 0.5]
    with pytest.raises(ValueError, match="no down channel"):
        per_spin_channel({"up": [1.0, 1.0, 1.0]}, "polarized")
