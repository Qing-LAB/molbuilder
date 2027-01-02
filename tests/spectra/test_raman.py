"""The Raman view's numbers -- `engines/vibration-raman.md` § 2 and § 6.1.

Three silent failures a SIESTA run cannot show by itself, since every
frame's spectrum goes through the same arithmetic: the principal value or its
units wrong (the Kramers-Kronig real part against a Lorentz oscillator's
closed form); the real part wrong beside a line as narrow as a run stores it,
where a laser near a transition reads it (against a Gaussian's closed form,
Dawson's function); and the broadening composed wrong (a run's spectrum
widened after the run against the same transitions spread at the wider width
directly, which `engines/vibration-siesta-run.md` § 11 measured exact on SIESTA's own output).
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
#: `engines/vibration-siesta-run.md` § 9, *Optical resolution*), here up to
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
    """`engines/vibration-raman.md` § 2 (the view's asks, read by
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
    """`engines/vibration-raman.md` § 2 (step 2: never narrower than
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
    """`engines/vibration-raman.md` § 2: a Raman view asked of a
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


def _carried_co2_optical(root):
    """The carried CO2's result and its optical calls' data, read back."""
    from molbuilder.sidecars.spectra import read_vibration_result
    from molbuilder.spectra.optical_data import read_optical_data
    from support.real_runs import carried
    run = carried(root, "CO2") / "01_freq" / "run-0"
    return (read_vibration_result(run / "CO2.spectra.json"),
            read_optical_data(run / "CO2.optical.nc"))


def test_each_frames_homo_lumo_gap_is_read_back_as_written(
        isolated_projects_root, tmp_path):
    """`model/datafiles.md` § 9.3; `engines/vibration-raman.md` § 5, *a
    molecule's gap*: each frame's HOMO-LUMO gap, per spin channel, written
    by the optical calls' one writer and read back by its one reader -- the
    equilibrium's number as written, a frame whose channel had no state on
    one side and a frame with none recorded each ``None``, every frame its
    own.  The carried CO2's optical calls, written again with those gaps.
    THE SILENT FAILURE: a gap read back on another frame, or a channel with
    no gap read as a number."""
    from molbuilder.spectra.optical_data import (read_optical_data,
                                                 write_optical_data)
    result, whole = _carried_co2_optical(isolated_projects_root)
    frames = whole["frames"]
    eq = next(k for k, f in enumerate(frames) if f["mode"] is None)
    other = next(k for k in range(len(frames)) if k != eq)
    gaps = [None] * len(frames)
    gaps[eq], gaps[other] = [7.9], [None]
    for f, g in zip(frames, gaps):
        f["homo_lumo_gap_ev"] = g
    path = write_optical_data({**whole, "engine": result.engine},
                              tmp_path / "CO2.optical.nc")
    back = [f.get("homo_lumo_gap_ev")
            for f in read_optical_data(path)["frames"]]
    expect = [None] * len(frames)
    expect[eq] = [pytest.approx(7.9)]
    assert back == expect, back


@pytest.mark.parametrize("cut_ev", [9.5, 14.0, 20.0],
                         ids=["near-the-gap", "mid-range", "the-runs-own"])
def test_the_spectra_cut_lower_are_the_runs_own_cut_there(
        isolated_projects_root, cut_ev):
    """`engines/vibration-raman.md` § 5, the lower cuts;
    `science/vibrational-optical-response.md` § 3.1d: the view with its
    spectra cut at an energy is the run's own data with every frame's eps2
    truncated there -- what a lower cutoff would have given, read from the
    run -- and cut at the run's own cutoff (20 eV) the view itself.  On the
    carried CO2, every mode's strength at the laser and static, and the
    equilibrium's polarizability.  THE SILENT FAILURE: a cut read by hand
    in one place and by the view in another, each its own arithmetic."""
    import copy
    from molbuilder.spectra.raman import raman_view
    result, whole = _carried_co2_optical(isolated_projects_root)
    grid = np.asarray(whole["photon_energy_ev"])
    kept = int(np.searchsorted(grid, cut_ev, side="right"))
    by_hand = copy.deepcopy(whole)
    by_hand["photon_energy_ev"] = list(grid[:kept])
    for f in by_hand["frames"]:
        if f.get("eps2") is not None:
            f["eps2"] = np.asarray(f["eps2"])[:, :kept]
    cut = raman_view(result, whole, laser_nm=633.0, cut_ev=cut_ev,
                     states={}, run_state=None)
    truncated = raman_view(result, by_hand, laser_nm=633.0, states={},
                           run_state=None)
    assert cut.spectra_cut_ev == cut_ev
    assert [(m.strength_laser_a4_amu, m.strength_static_a4_amu)
            for m in cut.modes] == \
        [(m.strength_laser_a4_amu, m.strength_static_a4_amu)
         for m in truncated.modes]
    assert (cut.alpha_static_a3, cut.alpha_laser_real_a3) == \
        (truncated.alpha_static_a3, truncated.alpha_laser_real_a3)


def test_a_cut_above_the_runs_own_cutoff_is_refused_naming_it(
        isolated_projects_root):
    """`engines/vibration-raman.md` § 5, the lower cuts: nothing lies above the run's cutoff
    to cut -- a cut there is refused, naming the run's cutoff and the ask
    it refuses (``cut_ev``), never read as the whole spectrum."""
    from molbuilder.spectra.raman import RamanError, raman_view
    result, whole = _carried_co2_optical(isolated_projects_root)
    with pytest.raises(RamanError) as refused:
        raman_view(result, whole, laser_nm=633.0, cut_ev=25.0, states={},
                   run_state=None)
    assert refused.value.key == "cut_ev"
    assert "above the run's own cutoff, 20 eV (Optical.Energy.Maximum)" in \
        str(refused.value), refused.value


@pytest.mark.parametrize("gap_ev,laser_nm,why,failed", [
    (None, 633.0, "records no HOMO-LUMO gap at the equilibrium", False),
    (7.9, 633.0, "", False),
    (12.0, 633.0, "is not above the molecule's HOMO-LUMO gap, 12 eV", False),
    (7.9, 248.0, "is not above twice the laser's photon energy, 10 eV",
     False),
    (None, 633.0, "its optical call at the equilibrium is failed", True),
], ids=["no-gap-recorded", "every-cut-above-both", "a-cut-below-the-gap",
        "a-cut-below-twice-a-uv-laser", "the-equilibrium-failed"])
def test_the_three_cuts_say_how_far_a_strength_moves_only_above_the_gap_and_twice_the_laser(
        isolated_projects_root, gap_ev, laser_nm, why, failed):
    """`science/vibrational-optical-response.md` § 3.1d, *Where the
    estimate says something* (the person, 2026-12-09); `engines/vibration-raman.md`
    § 4, items 5 and 6: the carried CO2 read again with its spectra cut at 0.45, 0.50
    and 0.55 of its 20 eV cutoff -- 9, 10 and 11 eV -- each active mode's
    largest relative move at the laser, and only where every cut lies above
    the molecule's HOMO-LUMO gap at the equilibrium and above twice the
    laser's photon energy; else why, naming what the lowest cut is not
    above.  A leftover's move means nothing (§ 3.2b there), so the bends
    and the mixed stretch get none.  The gap is set on the equilibrium
    frame for each case (the carried run's own is 8.37 eV), none where the
    case says so.  An equilibrium whose optical call failed -- the modes'
    calls run after it, a central difference needing none of it; its frame
    the fill, its state *failed* as the run's calls answer it -- is said so
    in the word a side's row says it by, never as a file that records no
    gap."""
    import copy
    from molbuilder.runpoints import FAILED
    from molbuilder.spectra.raman import cut_estimate, raman_view
    result, whole = _carried_co2_optical(isolated_projects_root)
    optical = copy.deepcopy(whole)
    for f in optical["frames"]:
        if f["mode"] is None:
            f["homo_lumo_gap_ev"] = None if gap_ev is None else [gap_ev]
            if failed:
                f["eps2"] = None
    states = {(None, 0): FAILED} if failed else {}
    view = raman_view(result, optical, laser_nm=laser_nm, states=states,
                      run_state=None)
    got = cut_estimate(result, optical, view, states=states)
    assert got.cuts_ev == pytest.approx((9.0, 10.0, 11.0))
    assert (why in got.why) and bool(got.why) == bool(why), got.why
    if why:
        assert got.moves == {}
        return
    cuts = [raman_view(result, optical, laser_nm=laser_nm, cut_ev=c,
                       states={}, run_state=None)
            for c in (9.0, 10.0, 11.0)]
    expect = {}
    for k, m in enumerate(view.modes):
        moves = [(c.modes[k].strength_laser_a4_amu - m.strength_laser_a4_amu)
                 / m.strength_laser_a4_amu for c in cuts]
        expect[m.index_1based] = (max(moves, key=abs) if m.raman_active
                                  else None)
    assert [m.index_1based for m in view.modes if m.raman_active] == [4]
    assert got.moves == pytest.approx(expect)


def test_a_stage_in_the_table_across_the_stages_is_cut_lower_by_its_columns_verdicts(
        isolated_projects_root):
    """`engines/vibration-raman.md` § 4, item 5 (the person, 2026-12-15): a
    stage read into the table across the stages gives a move for each mode
    the merged column marks Raman-active -- the column the person reads --
    never by its own view's verdicts, so no row reads inactive with a move
    beside it, or active with none.  The carried CO2 at 633 nm, its gap
    set to 7.9 eV: its own view marks the symmetric stretch (mode 4) alone
    active; a merged column judged otherwise -- the antisymmetric stretch
    (mode 3) active, the symmetric not -- moves the one and not the
    other."""
    import copy
    from molbuilder.spectra.raman import cut_estimate, raman_view
    result, whole = _carried_co2_optical(isolated_projects_root)
    optical = copy.deepcopy(whole)
    for f in optical["frames"]:
        if f["mode"] is None:
            f["homo_lumo_gap_ev"] = [7.9]
    view = raman_view(result, optical, laser_nm=633.0, states={},
                      run_state=None)
    assert [m.index_1based for m in view.modes if m.raman_active] == [4]
    column = {1: False, 2: False, 3: True, 4: False}
    got = cut_estimate(result, optical, view, active=column, states={})
    assert {k for k, v in got.moves.items() if v is not None} == {3}, \
        got.moves


def test_a_deck_whose_vibration_block_lacks_its_raman_is_refused_by_name(
        isolated_projects_root):
    """`engines/vibration-siesta-run.md` § 4: the force constants' reader,
    which the record step and the run's plugin both read through, refuses a
    `vibration` block with no `raman` -- what the optical calls are planned
    by -- naming the deck and the key, and *prepare the stage again*; never
    a bare ``KeyError`` from deep inside the planning.  The carried CO2's
    force-constant deck, its block's ``raman`` key renamed; the refusal
    comes before any output is read."""
    from molbuilder.spectra.siesta_vibration import (VibrationUnreadable,
                                                     read_force_constant_run)
    from support.real_runs import carried
    fc = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0" / "fc"
    deck = fc / "CO2_01_freq.fdf"
    deck.write_text(deck.read_text().replace('#   "raman":',
                                              '#   "raman_was":', 1))
    with pytest.raises(VibrationUnreadable) as refused:
        read_force_constant_run(deck)
    assert str(refused.value) == ("CO2_01_freq.fdf's vibration block states "
                                  "no raman: prepare the stage again")


def test_the_result_kept_names_an_imaginary_mode_pushed_only_once_it_was(
        isolated_projects_root):
    """`engines/vibration-raman.md` § 3.2, *the modes computed*: the Methods
    sentence a result's file keeps names a mode only once both its sides have
    run, so a job killed at its time limit, which writes nothing more, never
    leaves the file saying an imaginary mode was pushed when its calls never
    ran.  Asked of the writer, on the carried CO2's own result, run and
    index.  Two named needs: no carried run has an imaginary mode, so mode 1
    is made one; and none is stopped, so its two calls lose what their run
    wrote of them -- the index as the job reads it before they start."""
    import json
    from dataclasses import replace
    from types import SimpleNamespace
    from molbuilder import runpoints
    from molbuilder.deck_record import extract_vibration_record
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.spectra.siesta_vibration import _with_raman_phase
    from support.real_runs import carried
    run_dir = (carried(isolated_projects_root, "CO2") / "01_freq" / "run-0")
    res = parse_spectra_json(run_dir / "CO2.spectra.json")
    res = replace(res, modes=[
        replace(m, has_imag=True, frequency_cm1=-50.0)
        if m.index_1based == 1 else m for m in res.modes])
    # ...what the writer reads of the run: its deck's record (the carried
    # run leaves SIESTA's own output out).
    run = SimpleNamespace(record=extract_vibration_record(
        (run_dir / "fc" / "CO2_01_freq.fdf").read_text()))
    assert res.optical["step"]["rule"] == "zero_point_fraction"
    index = json.loads((run_dir / "CO2_01_freq.points.json").read_text())

    def kept():
        return _with_raman_phase(res, run, res.optical,
                                 runpoints.rows_of(index, run_dir),
                                 True).methods_text

    assert "mode 1" in kept()
    for point in index["points"]:
        if point["facts"].get("mode") == 1:
            point.update(started=None, ended=None, exit=None, verdict=None)
    index.update(finish=None, finished=None, outcome=None, pick_ended=None)
    assert "mode 1" not in kept()
