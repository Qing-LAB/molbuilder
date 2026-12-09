"""The Raman view's numbers -- `engines/vibration.md` § 5.11, parts 10 and 13.

Three silent failures a SIESTA run cannot show by itself, since every
frame's spectrum goes through the same arithmetic: the principal value or its
units wrong (the Kramers-Kronig real part against a Lorentz oscillator's
closed form); the real part wrong beside a line as narrow as a run stores it,
where a laser near a transition reads it (against a Gaussian's closed form,
Dawson's function); and the broadening composed wrong (a run's spectrum
widened after the run against the same transitions spread at the wider width
directly, which § 5.11, part 12 measured exact on SIESTA's own output).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from molbuilder.constants import RYDBERG_EV
from molbuilder.spectra.raman import (eps1_minus_one, photon_energy_ev,
                                      spreader)

#: SIESTA's grid at a run width of 0.002 Ry (0.0272 eV, about the default
#: 0.027 eV): Optical.Broaden / 10 apart (`Src/optical.F`;
#: `engines/vibration.md` § 5.11, part 9, *Optical resolution*), here up to
#: SIESTA's own cutoff, 10 Ry -- a longer axis than molbuilder's default
#: 20 eV (*Optical spectrum cutoff*), so the transform is checked well past
#: every line it is given.
RUN_EV = 0.002 * RYDBERG_EV
GRID = np.arange(0.0, 10.0 * RYDBERG_EV + RUN_EV / 20, RUN_EV / 10)

#: A Lorentz oscillator, eV: eps = 1 + f / (w0^2 - w^2 - i g w).
W0, G, F = 5.0, 0.5, 10.0


def lorentz_eps2(w):
    return F * G * w / ((W0 ** 2 - w ** 2) ** 2 + (G * w) ** 2)


def lorentz_eps1_minus_one(w):
    return F * (W0 ** 2 - w ** 2) / ((W0 ** 2 - w ** 2) ** 2 + (G * w) ** 2)


@pytest.mark.parametrize("laser_nm", [None, 633.0, 248.0, 200.0],
                         ids=["static", "below-resonance", "at-resonance",
                              "above-resonance"])
def test_kramers_kronig_gives_a_lorentz_oscillators_real_part(laser_nm):
    """The real part at zero and at a laser below, at and above the
    oscillator's resonance equals its closed form -- the principal value's
    pole and the units of the photon energy."""
    omega = 0.0 if laser_nm is None else photon_energy_ev(laser_nm)
    got = eps1_minus_one(GRID, lorentz_eps2(GRID), omega)
    peak = F / (G * W0)          # the real part's scale near resonance
    assert got == pytest.approx(lorentz_eps1_minus_one(omega),
                                abs=1e-4 * peak)


@pytest.mark.parametrize("laser_nm,ev", [(633.0, 1.958676), (248.0, 4.999363),
                                         (200.0, 6.199210)])
def test_a_lasers_photon_energy_is_hc_over_its_wavelength(laser_nm, ev):
    """`web/spectra.md` § 3.3, the Raman at a laser: the photon energy the
    real part is read at is hc/λ -- hc = 1239.841984 eV·nm, CODATA 2018,
    written here -- so 633 nm is 1.959 eV, below the test's oscillator,
    248 nm 4.999 eV at it, 200 nm 6.199 eV above it: the rows the test
    above names are what their ids say.

    THE SILENT FAILURE: a wrong hc -- every Raman at a laser read at another
    energy, and the test above still green, since it reads its expectation
    at the same wrong energy."""
    assert photon_energy_ev(laser_nm) == pytest.approx(ev, rel=1e-6)


#: One transition at the run's own width -- the narrowest line a stored
#: spectrum holds, ten grid steps wide -- near a laser's energy.
LINE_EV = 2.0


def line_eps1_minus_one(w):
    """Its real part, closed form: a Gaussian's Hilbert transform is
    Dawson's function, ``(2/(pi s)) [D((w + e)/s) - D((w - e)/s)]``."""
    from scipy.special import dawsn
    s = RUN_EV
    return 2.0 / (math.pi * s) * (dawsn((w + LINE_EV) / s)
                                  - dawsn((w - LINE_EV) / s))


#: Where the laser sits against the line and the grid: between two grid
#: points near the line's top, on one, a hair above one, on the flank.
_NODE = GRID[np.argmin(np.abs(GRID - (LINE_EV + 0.3 * RUN_EV)))]


@pytest.mark.parametrize("omega", [LINE_EV + 0.3 * RUN_EV + 0.37 * RUN_EV / 10,
                                   _NODE, _NODE + 1e-9,
                                   LINE_EV - 2.0 * RUN_EV],
                         ids=["between-points", "on-a-point",
                              "a-hair-above-a-point", "on-the-flank"])
def test_kramers_kronig_holds_beside_a_narrow_line(omega):
    """The real part beside one transition as narrow as a run stores it
    equals the closed form wherever the laser sits on the grid -- the pole
    taken out by the spectrum's own value there, never a straight line's
    between two points."""
    eps2 = siesta_spread([(LINE_EV, 1.0)], RUN_EV)
    peak = np.max(np.abs(line_eps1_minus_one(GRID)))
    assert eps1_minus_one(GRID, eps2, omega) == pytest.approx(
        line_eps1_minus_one(omega), abs=1e-4 * peak)


def siesta_spread(sticks, width_ev):
    """Transitions ``(energy, weight)`` spread on the grid as SIESTA spreads
    them at ``Optical.Broaden`` = ``width_ev`` (`Src/optical.F`)."""
    out = np.zeros_like(GRID)
    for e, w in sticks:
        out += (w * np.exp(-((GRID - e) / width_ev) ** 2)
                / (math.sqrt(math.pi) * width_ev))
    return out


@pytest.mark.parametrize("width_ev", [0.03, 0.136, 1.36])
def test_a_run_widened_after_it_equals_the_wider_spread(width_ev):
    """A run's spectrum widened to ``width_ev`` after the run equals the
    same transitions spread at ``width_ev`` directly -- two of SIESTA's
    Gaussians make one."""
    sticks = [(3.0, 1.0), (3.05, 0.4), (7.2, 2.5), (20.0, 0.8)]
    widened = spreader(GRID, RUN_EV, width_ev)(siesta_spread(sticks, RUN_EV))
    direct = siesta_spread(sticks, width_ev)
    assert np.max(np.abs(widened - direct)) == pytest.approx(
        0.0, abs=1e-4 * np.max(direct))


#: WHAT A PAGE OR A SCRIPT ASKS, and what the door reads it as -- ``None``
#: refused by name.  A script's numbers are numpy's as often as Python's.
_ASKS = [
    ({"laser_nm": np.int64(532)}, {"laser_nm": 532.0, "broaden_ev": None}),
    ({"laser_nm": 633.0, "broaden_ev": np.float32(0.0625)},
     {"laser_nm": 633.0, "broaden_ev": 0.0625}),
    ({"laser_nm": True}, None),
    ({"laser_nm": "532"}, None),
]


@pytest.mark.parametrize("asked, read", _ASKS,
                         ids=["a numpy integer", "a numpy float",
                              "a truth value", "a text"])
def test_an_asked_laser_or_width_is_read_as_every_door_reads_a_number(
        asked, read):
    """`engines/vibration.md` § 5.11, part 10 (the view's asks, read by
    `spectra.raman.read_ask`) and `engines/vibration-frames.md` § 9.1
    (*a number*, the one reading every door asks, `units.
    finite_number`): the laser and the width are one finite real number
    each -- numpy's among them, as a script holds them -- never a truth
    value or a text, refused naming the ask.  THE SILENT FAILURE (to
    2.94.1): a script's `np.int64(532)` or `np.float32` width refused, in
    words calling a positive number not one."""
    from molbuilder.spectra.raman import RamanError, read_ask
    try:
        got = read_ask(asked)
    except RamanError as exc:
        got = exc
    if read is None:
        assert isinstance(got, RamanError) and "laser_nm is the laser's " \
            "wavelength in nm, a positive number" in str(got), got
    else:
        assert got == read, got


def test_a_width_below_the_runs_is_refused_naming_both_apart():
    """`engines/vibration.md` § 5.11, part 10 (step 2: never narrower than
    the run's own width): a width a hair below the run's -- one a person
    types back from a figure of more digits -- is refused naming the width
    as asked and the run's as shown (`width_words`), two different numbers.
    THE SILENT FAILURE (to 2.94.1): *a broadening of 0.0272114 eV is
    narrower than the run's own, 0.0272114 eV*, the asked width rounded to
    the run's shown figure."""
    from molbuilder.spectra.raman import RamanError, width_words
    asked = 0.02721138
    assert asked < RUN_EV
    with pytest.raises(RamanError) as refused:
        spreader(GRID, RUN_EV, asked)
    said = str(refused.value)
    assert (f"a broadening of {asked!r} eV is narrower than the run's own, "
            f"{width_words(RUN_EV)} eV") in said, said
    assert repr(asked) != width_words(RUN_EV)


def test_a_result_with_no_spectrum_to_take_a_laser_to_says_what_it_offers(
        isolated_projects_root):
    """`engines/vibration.md` § 5.11, part 10: a Raman view asked of a
    result whose Raman is not SIESTA's optical route is refused naming the
    route -- and says what the result offers instead, from its own facts: a
    PySCF result's activities, stored with its modes at no laser, where a
    script reads them.  Asked as a person's script asks it
    (`postprocess.raman_view`), of the carried methanol (a run with Compute
    Raman off is the SIESTA end-to-end's, `tests/test_siesta_vibration_e2e.py`,
    on a run it makes).  THE SILENT FAILURE (to 2.94.1): a dead end --
    *there is no spectrum to take a laser to* and nothing after it."""
    from molbuilder.postprocess import raman_view
    from molbuilder.spectra.raman import RamanError
    from support.real_runs import carried
    result = (carried(isolated_projects_root, "methanol") / "01_freq"
              / "run-0" / "methanol.spectra.json")
    with pytest.raises(RamanError) as refused:
        raman_view(result, laser_nm=633.0)
    said = " ".join(str(refused.value).split())
    assert ("there is no spectrum to take a laser to; its Raman activities, "
            "computed at no laser, are stored with its modes (each mode's "
            "raman_activity_a4_amu, engines/vibration-postprocessing.md "
            "§ 2)") in said, said


def test_points_finished_in_any_order_read_back_by_mode_and_side(
        isolated_projects_root):
    """`engines/vibration.md` § 5.12, item 4: the weights run a stage's
    optical calls in any order, and a job may stop part-way -- so what its
    optical data file holds is read by each frame's own mode, side and state
    (§ 5.11, part 8), never by the order the calls ran in.  The one view the
    Results tab and a person's script both reach (`raman_view`), on the
    carried CO2's data as a run ordered so would leave it: the equilibrium
    not yet run, the antisymmetric stretch's minus side not yet run, every
    other call done.  The finished modes keep the strengths a run in name
    order gives; the half-done mode gives no number and says which side is
    missing, *not ended*; the equilibrium's polarizability is absent, not guessed.  A
    guard: the view reads by mode and side since it began."""
    import copy
    from molbuilder.sidecars.spectra import read_vibration_result
    from molbuilder.spectra.optical_data import read_optical_data
    from molbuilder.spectra.raman import raman_view
    from support.real_runs import carried
    run = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0"
    result = read_vibration_result(run / "CO2.spectra.json")
    whole = read_optical_data(run / "CO2.optical.nc")
    part = copy.deepcopy(whole)
    for f in part["frames"]:
        if f["mode"] is None or (f["mode"] == 3 and f["side"] == -1):
            f["state"], f["eps2"] = "pending", None
    full = {m.index_1based: m for m in
            raman_view(result, whole, laser_nm=633.0).modes}
    got = raman_view(result, part, laser_nm=633.0)
    rows = {m.index_1based: m for m in got.modes}
    for k in (1, 2, 4):
        assert rows[k].state == "finished", rows[k]
        assert rows[k].strength_laser_a4_amu == full[k].strength_laser_a4_amu
    assert rows[3].strength_laser_a4_amu is None, rows[3]
    # A side with no result is *not ended* (`runs-of-points.md` § 1.3), the
    # data file's *pending* said so, the side named.
    assert rows[3].state == "not ended", rows[3]
    assert rows[3].why == "the −δQ side not ended", rows[3]
    assert got.alpha_static_a3 is None and got.alpha_laser_real_a3 is None
    assert rows[4].raman_active is True
