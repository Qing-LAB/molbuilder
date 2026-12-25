"""The activity decision: which modes are IR- and Raman-active.

Why this file exists.  A symmetry-forbidden intensity is zero in theory
and ~1e-9 on disk, so somebody has to decide where the line is.  The
plan's rule for W21 is that the decision has ONE home and is stored --
never re-invented as an epsilon in the viewer, where it could not be
tested against a real run.  These tests are that run.

The rule (`engines/vibration.md` § 6.6; the user, 2026-11-29: "Keep it:
one simple rule"): a mode is active above a share of its channel's
strongest real mode's strength -- a ten-thousandth by default, the
person's to change when reading (2026-11-30) -- in a channel that holds a
band; the widest gap among the strengths is stated beside the verdict,
never deciding it.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from molbuilder.spectra.activity import (
    DEFAULT_ACTIVITY_SHARE, CLASS_BOTH, CLASS_IR_ONLY, CLASS_PARTIAL,
    CLASS_RAMAN_ONLY, CLASS_SILENT, classify_modes,
)


def _real(values):
    """Every mode real -- the runs below hold no imaginary mode."""
    return [True] * len(values)


def test_co2_comes_back_mutually_exclusive():
    """The real CO2 run, and the rule of mutual exclusion.

    CO2 is centrosymmetric, so no mode may be both IR- and Raman-active
    -- a textbook selection rule, and the sharpest available check that
    the cut lands in the right place.  The numbers are the ones the W21
    design walk measured (2026-09-11): two bends and an asymmetric
    stretch carrying the IR, a symmetric stretch carrying the Raman, and
    residues from 3.6e-09 to 7.5e-08 standing for the forbidden halves.

    A cut placed too high loses the 14.74 Raman band; too low, and every
    residue becomes a band and every mode reads "both" -- which would
    break the selection rule this molecule exists to demonstrate.
    """
    ir = [32.85, 32.85, 4.8e-09, 613.04]
    raman = [1.0e-08, 7.5e-08, 14.74, 3.6e-09]

    rows = classify_modes(ir, raman, _real(ir), activity_share=DEFAULT_ACTIVITY_SHARE)

    assert [r["activity_class"] for r in rows] == [
        CLASS_IR_ONLY, CLASS_IR_ONLY, CLASS_RAMAN_ONLY, CLASS_IR_ONLY,
    ]
    assert not any(r["activity_class"] == CLASS_BOTH for r in rows), (
        "a centrosymmetric molecule cannot have a mode active in both "
        "channels -- the cut has let residue through as signal")


def test_a_channel_that_was_never_computed_is_not_silence():
    """``None`` and zero are different statements about the world.

    "We did not compute the IR" must never render as "this mode has no
    IR": the rug colours those differently, and conflating them would
    let a frequencies-only run look like a full silence measurement.
    """
    rows = classify_modes([None, None], [14.74, 3.6e-09], [True, True],
                          activity_share=DEFAULT_ACTIVITY_SHARE)

    assert [r["ir_active"] for r in rows] == [None, None]
    assert [r["raman_active"] for r in rows] == [True, False]
    assert [r["activity_class"] for r in rows] == [CLASS_PARTIAL,
                                                   CLASS_PARTIAL]


def test_a_mode_active_in_both_channels_is_reported_as_both():
    """Water is not centrosymmetric; mutual exclusion does not apply."""
    rows = classify_modes([55.0, 27.0], [9.1, 4.4], [True, True],
                          activity_share=DEFAULT_ACTIVITY_SHARE)
    assert [r["activity_class"] for r in rows] == [CLASS_BOTH, CLASS_BOTH]


def test_an_all_zero_channel_promotes_nothing():
    """With no peak there is no fraction to clear.

    Taking the largest residue as "the strongest band" would make noise
    active on exactly the runs where nothing happened -- a mode list of
    pure numerical dust would come back fully active.
    """
    from molbuilder.spectra.activity import channel_cut
    assert channel_cut([1e-9, 4e-9, 2e-9], [True] * 3, present_floor=1e-3,
                       activity_share=DEFAULT_ACTIVITY_SHARE).active == (False, False,
                                                            False)
    assert channel_cut([0.0, 0.0], [True] * 2, present_floor=0.0,
                       activity_share=DEFAULT_ACTIVITY_SHARE).active == (False, False)
    assert channel_cut([None, None], [True] * 2, present_floor=0.0,
                       activity_share=DEFAULT_ACTIVITY_SHARE).active == (None, None)


def test_silence_requires_both_channels_measured():
    rows = classify_modes([1e-9], [1e-9], [True], activity_share=DEFAULT_ACTIVITY_SHARE)
    assert rows[0]["activity_class"] == CLASS_SILENT


def test_discrimination_is_relative_but_presence_is_not():
    """Two different jobs, done by two different rules -- on purpose.

    WITHIN a channel that has a band, deciding which modes are active is
    RELATIVE, so it cannot depend on units: scaling a whole run up must
    not move a single mode across the line.

    Deciding whether the channel has a band AT ALL cannot be relative --
    there is nothing to be a fraction of -- so that gate is absolute and
    unit-bearing.  Scaling a run down until its strongest band is below
    observability therefore DOES change the answer, and should: a
    spectrum whose brightest line is 1e-9 km/mol has no lines.
    """
    ir = [32.85, 4.8e-09, 613.04]
    raman = [1.0e-08, 14.74, 3.6e-09]
    base = [r["activity_class"] for r in
            classify_modes(ir, raman, _real(ir), activity_share=DEFAULT_ACTIVITY_SHARE)]

    for scale in (1e3, 1e6, 1e9):
        scaled = [r["activity_class"] for r in
                  classify_modes([v * scale for v in ir],
                                 [v * scale for v in raman], _real(ir),
                                 activity_share=DEFAULT_ACTIVITY_SHARE)]
        assert scaled == base, (
            f"scaling UP by {scale} moved a mode across the line -- "
            f"within-channel discrimination must be unit-free")

    # ...and below observability, the bands are gone, not rescaled.
    faint = [r["activity_class"] for r in
             classify_modes([v * 1e-9 for v in ir],
                            [v * 1e-9 for v in raman], _real(ir),
                            activity_share=DEFAULT_ACTIVITY_SHARE)]
    assert set(faint) == {CLASS_SILENT}, (
        "a run whose strongest band is below the presence floor still "
        "reported active modes")


def test_mismatched_channel_lengths_raise():
    """One list of modes means one length; zipping to the shorter one
    would silently drop the tail of a run."""
    with pytest.raises(ValueError, match="channel lengths disagree"):
        classify_modes([1.0, 2.0], [1.0], [True, True],
                       activity_share=DEFAULT_ACTIVITY_SHARE)


# --------------------------------------------------------------------- #
#  The line is a share of the strongest; the gap is stated beside it    #
# --------------------------------------------------------------------- #

def test_symmetry_breaking_leakage_is_not_a_band():
    """The defect a fixed 1e-6 floor shipped, and the case that found it.

    Ethylene built through the UI is an RDKit geometry relaxed to a
    finite gradient tolerance, so it is not exactly D2h.  Its two
    IR-active C-H stretches leak into Raman at 3.3e-06 and 1.5e-06 of
    the Raman peak -- above a 1e-6 line, so both were labelled active in
    BOTH channels, which centrosymmetry forbids outright.

    The numbers below are that run's: the leakage under a ten-thousandth
    of the strongest, the weakest real band (6.5e-03) above it.
    """
    raman = [212.9, 143.1, 37.31, 10.57, 1.721, 1.381,     # allowed
             7.07e-4, 3.25e-4,                             # leakage
             2.4e-7, 1.2e-7, 8.4e-7, 3.2e-8]               # residue
    from molbuilder.spectra.activity import channel_cut
    active = channel_cut(raman, _real(raman), present_floor=1e-3,
                         activity_share=DEFAULT_ACTIVITY_SHARE).active
    assert sum(bool(a) for a in active) == 6, (
        "only the six genuinely Raman-active modes may come back active; "
        "symmetry-breaking leakage is not a band")


def test_the_same_molecule_classifies_the_same_on_a_worse_geometry():
    """The property a fixed threshold in the channel's unit could not hold.

    Where the residue sits depends on the CALCULATION -- geometry,
    basis, grid, convergence.  Whether a mode is allowed depends on the
    SYMMETRY.  Same six bands, residue two orders apart: both under a
    ten-thousandth of the strongest, one answer for one molecule.
    """
    bands = [212.9, 143.1, 37.31, 10.57, 1.721, 1.381]
    clean = bands + [2.4e-7, 1.2e-7, 8.4e-7, 3.2e-8, 6.8e-7, 3.1e-7]
    noisy = bands + [7.07e-4, 3.25e-4, 2.4e-7, 1.2e-7, 8.4e-7, 3.2e-8]
    from molbuilder.spectra.activity import channel_cut
    assert sum(bool(a) for a in channel_cut(
        clean, _real(clean), present_floor=1e-3,
        activity_share=DEFAULT_ACTIVITY_SHARE).active) == sum(
        bool(a) for a in channel_cut(
            noisy, _real(noisy), present_floor=1e-3,
            activity_share=DEFAULT_ACTIVITY_SHARE).active) == 6


def test_a_channel_with_nothing_to_separate_is_left_alone():
    """Water: three modes, all allowed, widest gap 0.7 decades -- no gap
    two decades wide is named, and every band, each above a
    ten-thousandth of the strongest, is active."""
    from molbuilder.spectra.activity import channel_cut
    values = [76.91, 36.82, 6.817]
    c = channel_cut(values, _real(values), present_floor=1e-3,
                    activity_share=DEFAULT_ACTIVITY_SHARE)
    assert c.found == "no gap"
    assert all(c.active)


def test_a_gap_between_two_bands_is_named_too_high():
    """A molecule with no forbidden modes but a wide dynamic range has its
    widest gap BETWEEN TWO REAL BANDS: it is named too high to be the line
    between bands and leftovers, and every band above a ten-thousandth of
    the strongest stays active."""
    from molbuilder.spectra.activity import channel_cut
    values = [1.0, 1e-2, 8e-3, 7e-3]                       # gap at 1e-1
    c = channel_cut(values, _real(values), present_floor=0.0,
                    activity_share=DEFAULT_ACTIVITY_SHARE)
    assert c.found == "gap too high"
    assert sum(bool(a) for a in c.active) == 4


def test_a_narrow_gap_low_down_is_not_named_a_gap():
    """The minimum width alone: the widest gap here, 1.8 decades from
    10^-2.15 to 10^-3.95 of the strongest, has its middle at 8.9e-4, below
    a thousandth -- low enough -- but is not two decades wide: a continuum
    of weak bands, not two clusters, so it is named ``no gap``.  Every
    value lies above a ten-thousandth of the strongest, so every mode is
    active."""
    from molbuilder.spectra.activity import channel_cut
    values = [50.0 * r for r in
              (1.0, 10 ** -0.8, 10 ** -1.6, 10 ** -2.15, 10 ** -3.95)]
    c = channel_cut(values, _real(values), present_floor=0.0,
                    activity_share=DEFAULT_ACTIVITY_SHARE)
    assert c.found == "no gap", "a 1.8-decade gap is a slope, not a separation"
    assert c.widest_gap_decades == pytest.approx(1.8)
    assert sum(bool(a) for a in c.active) == 5


# --------------------------------------------------------------------- #
#  What the rule did, stated -- the one door both engines' verdicts ask  #
# --------------------------------------------------------------------- #

#: EACH OUTCOME OF THE RULE, one row: the strengths (Å⁴/amu) and whether
#: each mode's frequency is real, what the widest gap is named, the cut,
#: the two strengths the widest gap lies between (``None`` where there are
#: fewer than two above zero), and the verdicts -- a ten-thousandth of the
#: strongest real mode's strength (the user, 2026-11-29: "Keep it: one
#: simple rule").  Real runs' strengths: ethylene's Raman (the cases
#: above), PySCF's CO2, water's, and SIESTA's CO2 at 150 and 500 Ry, at
#: 633 nm along z -- the 500 Ry one the carried calculation computed to
#: 3 Ry, measured 2026-11-29.
_ETHYLENE = [212.9, 143.1, 37.31, 10.57, 1.721, 1.381, 7.07e-4, 3.25e-4,
             2.4e-7, 1.2e-7, 8.4e-7, 3.2e-8]
CUT_ROWS = {
    # Ethylene: 3.3 decades between its weakest band and its leakage.
    "ethylene's Raman": (
        _ETHYLENE, None, "gap", 212.9e-4, 1.381, 7.07e-4,
        [True] * 6 + [False] * 6),
    # PySCF's CO2: a gap of 8.3 decades, its middle at 7e-5 of the band.
    "PySCF's CO2": (
        [1.0e-08, 7.5e-08, 14.74, 3.6e-09], None, "gap", 14.74e-4, 14.74,
        7.5e-08, [False, False, True, False]),
    # SIESTA's CO2 at 500 Ry, Raman for all four modes: the bends' rounding,
    # the antisymmetric stretch at 3.6e-6 of the band -- its
    # mixed share -- and the band.  The widest gap, 12.4 decades, lies
    # between the mixed stretch and the rounding; the mixed stretch lies
    # under a ten-thousandth of the band: inactive, the decision's own case
    # (the widest-gap rule read it active).
    "SIESTA's CO2 at 500 Ry": (
        [4.9e-18, 7.02e-17, 1.603e-4, 45.07], None, "gap", 45.07e-4,
        1.603e-4, 7.02e-17, [False, False, False, True]),
    # Water: nothing two decades wide; every band above the line.
    "water": (
        [76.91, 36.82, 6.817], None, "no gap", 76.91e-4, 36.82, 6.817,
        [True, True, True]),
    # SIESTA's CO2 at 150 Ry, its two stretches (the method's § 3.2b): 2.3
    # decades, the middle at 7 % of the strongest -- too high to be the
    # line between bands and leftovers -- and both above the line.
    "SIESTA's CO2 at 150 Ry": (
        [44.8, 0.231], None, "gap too high", 44.8e-4, 44.8, 0.231,
        [True, True]),
    # One strength above zero, one mode not computed.
    "one strength": (
        [45.1, 0.0, None], None, "one strength", 45.1e-4, None, None,
        [True, False, None]),
    # The strongest at or below the band floor: every mode with a strength
    # inactive.
    "no band": (
        [2.0e-5, 1.0e-9], None, "no band", 1e-3, None, None,
        [False, False]),
    # An imaginary mode is never the reference (`science/vibrational-
    # optical-response.md` § 2.3): SIESTA's CO2 at 150 Ry beside a mode of
    # imaginary frequency carrying 9e5 -- the line a ten-thousandth of the
    # strongest REAL mode's strength, 44.8, not of 9e5, which would put it
    # at 90 and call both stretches inactive.
    "an imaginary mode beside the bands": (
        [9.0e5, 44.8, 0.231], [False, True, True], "gap too high", 44.8e-4,
        9.0e5, 44.8, [True, True, True]),
    # Every mode computed imaginary: nothing real to judge by -- no line, no
    # verdict, never "inactive" (`engines/vibration.md` § 6.6).
    "every mode computed imaginary": (
        [9.0e5, 45.0], [False, False], "no real strength", None, None, None,
        [None, None]),
    # Nothing computed yet: the same.
    "nothing computed": (
        [None, None], None, "no real strength", None, None, None,
        [None, None]),
}


@pytest.mark.parametrize("row", list(CUT_ROWS))
def test_the_rule_says_where_it_cut_and_the_gap_beside_it(row):
    """The cut a verdict was given by is stated, and is the one it took;
    the widest gap is stated beside it, never deciding.

    GOAL: a stored class that is not the rule's -- the verdict asked first
    of the writers' one derivation (`spectra.derived.mode_derivations`), as
    a result states it, the one door every release has, so the rule before
    this one fails here at that assertion; a view that states one cut and judges by another
    -- two functions deciding one rule; a gap stated that is not the
    widest; a mixed stretch read Raman-active because the widest gap lies
    below it (SIESTA's CO2 at 500 Ry, which the widest-gap rule read so);
    an imaginary mode taken as the reference.  CONTRACT:
    `engines/vibration.md` § 6.6, the rule and *What the rule did is
    stated, and asked of one door*; `science/vibrational-optical-
    response.md` § 3.2b (the user's decisions of 2026-11-22 and
    2026-11-29).
    """
    from molbuilder.spectra.derived import mode_derivations
    values, real, found, cut, above, below, active = CUT_ROWS[row]
    real = _real(values) if real is None else real
    # THE VERDICT AS A RESULT STATES IT, first: each mode a row of a PySCF
    # result, its Raman activity the value, its frequency real or not.
    rows = [{"frequency_cm1": 1000.0 if r else -100.0, "has_imag": not r,
             "raman_activity_a4_amu": v, "ir_intensity_km_mol": None}
            for v, r in zip(values, real)]
    assert [d["raman_active"] for d in mode_derivations(rows, None)] == \
        active
    from molbuilder.spectra.activity import channel_cut
    c = channel_cut(values, real, present_floor=1e-3,
                    activity_share=DEFAULT_ACTIVITY_SHARE)
    assert list(c.active) == active
    assert c.found == found
    assert (c.cut is None if cut is None
            else c.cut == pytest.approx(cut, rel=1e-12)), c.cut
    # THE BAND AS A PAGE IS ANSWERED: none for a channel no mode states --
    # not computed -- else whether it holds one, in the rule's word.
    assert c.band() == (None if all(v is None for v in values) else
                        {"holds_a_band": found not in ("no band",
                                                       "no real strength"),
                         "found": found}), c.band()
    if above is None:
        assert c.above_gap is None and c.below_gap is None
    else:
        assert (c.above_gap, c.below_gap) == pytest.approx((above, below))
        assert c.widest_gap_decades == pytest.approx(math.log10(above / below))


#: THE CUT IN WORDS, a row per outcome -- each sentence the one
#: `engines/vibration.md` § 6.6 states for it (*The cut in words*), the
#: sentence a page shows as served (`engines/vibration-raman.md` § 2): the strengths, whether
#: each mode's frequency is real (``None``: every one), and the sentence --
#: each number in exactly three significant figures (the user, 2026-11-30:
#: "True three figures"), 0.00016 as 0.000160.
WORDS_ROWS = {
    "SIESTA's CO2 at 150 Ry": (
        [44.8, 0.231], None,
        "Raman-active above 0.00448 Å⁴/amu, a ten-thousandth of the "
        "strongest; the widest gap among the strengths, 2.3 decades, "
        "between 44.8 and 0.231 Å⁴/amu, has its middle above a thousandth "
        "of the strongest — too high to be taken as the line between bands "
        "and leftovers"),
    "SIESTA's CO2 at 500 Ry": (
        [4.9e-18, 7.02e-17, 1.603e-4, 45.07], None,
        "Raman-active above 0.00451 Å⁴/amu, a ten-thousandth of the "
        "strongest; the widest gap among the strengths, 12.4 decades, lies "
        "between 0.000160 and 7.02e-17 Å⁴/amu"),
    "water": (
        [76.91, 36.82, 6.817], None,
        "Raman-active above 0.00769 Å⁴/amu, a ten-thousandth of the "
        "strongest; no gap of 2 decades separates the strengths (the "
        "widest, 0.7 decades, between 36.8 and 6.82 Å⁴/amu)"),
    "one strength": (
        [45.1, 0.0, None], None,
        "Raman-active above 0.00451 Å⁴/amu, a ten-thousandth of the "
        "strongest; one strength above zero, no gap among the strengths to "
        "state"),
    "no band": (
        [2.0e-5, 1.0e-9, None], None,
        "no band: the strongest, 2.00e-05 Å⁴/amu, is at or below 0.00100 "
        "Å⁴/amu — every mode with a strength inactive"),
    "every mode computed imaginary": (
        [9.0e5, 45.0], [False, False], "no real mode's strength to judge by"),
}


@pytest.mark.parametrize("row", list(WORDS_ROWS))
def test_the_cut_is_said_in_one_sentence(row):
    """The sentence a page shows is the rule's own answer in words: the
    line, its share of the strongest by the one table of shares, and the
    widest gap as information -- never "a band, not a residue" of a
    strength the rule calls active, and under no band, only the modes
    with a strength called inactive (a mode not yet computed has no
    verdict), and with no real mode's strength no line at all.
    CONTRACT: `engines/vibration-raman.md` § 2; `engines/vibration.md` § 6.6."""
    from molbuilder.spectra.activity import channel_cut, cut_words
    values, real, words = WORDS_ROWS[row]
    c = channel_cut(values, _real(values) if real is None else real,
                    present_floor=1e-3, activity_share=DEFAULT_ACTIVITY_SHARE)
    assert cut_words(c, unit="Å⁴/amu", active_word="Raman-active") == words


# --------------------------------------------------------------------- #
#  The share is the person's, when the results are read                 #
# --------------------------------------------------------------------- #

#: THE SAME MEASURED STRENGTHS AT ANOTHER SHARE, a row each: the strengths
#: (Å⁴/amu, every mode real), the share asked, the verdicts, and the cut's
#: sentence.  SIESTA's CO2 at 500 Ry: its antisymmetric stretch 3.6e-6 of the
#: band -- inactive at a ten-thousandth, active at a
#: millionth; at 150 Ry, its two stretches 5.1e-3 apart -- active at a
#: thousandth, the mixed one inactive at a hundredth (the 500 Ry one the
#: carried calculation computed to 3 Ry, measured 2026-11-29).
_CO2_500_RY = [4.9e-18, 7.02e-17, 1.603e-4, 45.07]
_CO2_150_RY = [44.8, 0.231]
SHARE_ROWS = {
    "500 Ry at a ten-thousandth": (
        _CO2_500_RY, 1e-4, [False, False, False, True],
        "Raman-active above 0.00451 Å⁴/amu, a ten-thousandth of the "
        "strongest; the widest gap among the strengths, 12.4 decades, lies "
        "between 0.000160 and 7.02e-17 Å⁴/amu"),
    "500 Ry at a millionth": (
        _CO2_500_RY, 1e-6, [False, False, True, True],
        "Raman-active above 4.51e-05 Å⁴/amu, 1e-06 of the strongest; the "
        "widest gap among the strengths, 12.4 decades, lies between 0.000160 "
        "and 7.02e-17 Å⁴/amu"),
    "150 Ry at a thousandth": (
        _CO2_150_RY, 1e-3, [True, True],
        "Raman-active above 0.0448 Å⁴/amu, a thousandth of the strongest; "
        "the widest gap among the strengths, 2.3 decades, between 44.8 and "
        "0.231 Å⁴/amu, has its middle above a thousandth of the strongest — "
        "too high to be taken as the line between bands and leftovers"),
    "150 Ry at a hundredth": (
        _CO2_150_RY, 1e-2, [True, False],
        "Raman-active above 0.448 Å⁴/amu, a hundredth of the strongest; "
        "the widest gap among the strengths, 2.3 decades, between 44.8 and "
        "0.231 Å⁴/amu, has its middle above a thousandth of the strongest — "
        "too high to be taken as the line between bands and leftovers"),
}


@pytest.mark.parametrize("row", list(SHARE_ROWS))
def test_the_verdict_is_taken_at_the_share_asked_and_says_it(row):
    """GOAL: a share asked and the verdicts taken at another -- the default
    kept where the person asked a millionth, the mixed stretch at 500 Ry
    still inactive -- or a cut whose words name a share it was not drawn
    at.  The classes asked first as the load door asks them
    (`derived.activity_classes`, each mode a PySCF result's row, its Raman
    activity the value), then the rule's door, its cut that share of the
    strongest and its words naming it -- by the one table of shares, any
    other share as its number.  CONTRACT: `engines/vibration.md` § 6.6, *The
    share is the person's to judge* (the user, 2026-11-30), `engines/vibration-raman.md` § 2's
    words."""
    from molbuilder.spectra.activity import channel_cut, cut_words
    from molbuilder.spectra.derived import activity_classes
    values, share, active, words = SHARE_ROWS[row]
    rows = [{"frequency_cm1": 1000.0, "has_imag": False,
             "raman_activity_a4_amu": v, "ir_intensity_km_mol": None}
            for v in values]
    assert [d["raman_active"] for d in activity_classes(rows, activity_share=share)] \
        == active
    c = channel_cut(values, _real(values), present_floor=1e-3, activity_share=share)
    assert (list(c.active), c.share) == (active, share)
    assert c.cut == pytest.approx(share * max(values), rel=1e-12), c.cut
    assert cut_words(c, unit="Å⁴/amu", active_word="Raman-active") == words


def test_a_class_changes_with_the_share_on_two_channels():
    """GOAL: a share asked and the classes kept at the default -- or one
    channel's verdict taken at it and the other's not, the class a mix of
    two shares.  PySCF's CO2 (the measured rows above): at the default its
    bends are IR-only, its symmetric stretch Raman-only, its asymmetric
    stretch IR-only; at a tenth of each channel's strongest the bends'
    32.85 km/mol lies under 61.3, so both bends are silent, the others as
    they were.  CONTRACT: `engines/vibration.md` § 6.6 (the share the
    person's; the classes each channel's verdicts at it)."""
    from molbuilder.spectra.derived import activity_classes
    rows = [{"frequency_cm1": 1000.0, "has_imag": False,
             "ir_intensity_km_mol": ir, "raman_activity_a4_amu": raman}
            for ir, raman in zip([32.85, 32.85, 4.8e-09, 613.04],
                                 [1.0e-08, 7.5e-08, 14.74, 3.6e-09])]
    classes = lambda share: [c["activity_class"]
                             for c in activity_classes(rows, activity_share=share)]
    assert (classes(DEFAULT_ACTIVITY_SHARE), classes(0.1)) == (
        [CLASS_IR_ONLY, CLASS_IR_ONLY, CLASS_RAMAN_ONLY, CLASS_IR_ONLY],
        [CLASS_SILENT, CLASS_SILENT, CLASS_RAMAN_ONLY, CLASS_IR_ONLY])


@pytest.mark.parametrize("asked, read", [
    (None, 1e-4), (0.01, 0.01), (0, None), (1, None), ("0.01", None),
    (np.float32(0.25), 0.25), (np.float64(0.01), 0.01)],
    ids=["unsaid", "a hundredth", "nothing", "the whole", "a word",
         "numpy's float32", "numpy's float64"])
def test_a_share_is_read_by_one_rule(asked, read):
    """GOAL: a share outside the rule's (0, 1) taken -- 0 calls every mode
    with a strength active, 1 none (a 1 meant as 1 %) -- or a share unsaid
    read as anything but the default; a share in words taken, or numpy's
    real numbers refused in words that call them no number; refused in the
    one sentence every door says, naming what a share is -- the rule's own
    door, `channel_cut`, asked by a script directly, alike.  A truth value
    has no row: read as a number it would be 1, refused here all the same,
    so no row of it could fail -- that it is no number is the number
    rule's (`units.finite_number`) and its own rows'.  CONTRACT:
    `engines/vibration.md` § 6.6 (`activity.read_share`: absent, a
    ten-thousandth; one real number strictly between 0 and 1, numpy's
    among them, never a truth value or text; every door reads it, the
    rule's own included)."""
    from molbuilder.spectra.activity import channel_cut, read_share

    def answer(door):
        """The share a door reads, or its refusal in its words."""
        try:
            return door(asked)
        except ValueError as refused:
            return str(refused)
    want = read if read is not None else (
        f"activity_share is a share of the strongest real mode's strength, "
        f"between 0 and 1 -- a ten-thousandth by default -- not {asked!r}")
    assert (answer(read_share),
            answer(lambda share: channel_cut(
                [45.1, 0.2], [True, True], present_floor=1e-3,
                activity_share=share).share)) == (want, want)
