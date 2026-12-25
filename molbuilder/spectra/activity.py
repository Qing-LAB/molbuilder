"""Is a mode active in a channel?  One home for that decision
(`engines/vibration.md` § 6.6).

A symmetry-forbidden mode has an intensity of exactly zero.  What
reaches ``.spectra.json`` is not zero -- it is floating-point residue
from a finite-difference derivative or a CPHF solve.  So "is this
IR-active" is a DECISION, not a read, and this module is where it is
made.  The rule must not be re-invented as an epsilon in the viewer: two
epsilons drift, and the one in the viewer cannot be tested against a real
run.

**The rule** (the user, 2026-11-29: "Keep it: one simple rule"): a mode is
active when its strength is above a share of the strongest real mode's, in
a channel that holds a band -- the share the person's to judge when the
results are read, a ten-thousandth by default (:data:`DEFAULT_ACTIVITY_SHARE`,
:func:`read_share`; the user, 2026-11-30), the stored classes always the
default's.  Two questions, two kinds of threshold, on purpose:

WHICH MODES ARE ACTIVE within a channel is relative -- a share of the
strongest -- because the channels carry incommensurate units (Å⁴/amu for
Raman, km/mol for IR) and a share does not move with a run's scale.

WHETHER THE CHANNEL CONTAINS A BAND AT ALL cannot be relative: with only
residue to look at, the largest residue becomes the reference and every
mode is promoted.  That question needs an absolute, unit-bearing floor,
and it is the only place one appears -- see ``CHANNEL_PRESENT_FLOOR_*``.
The consequence is deliberate and tested: scaling a run UP never moves a
mode across the line, while scaling it below observability empties the
channel.

**The widest gap is information, never deciding** (:class:`ChannelCut`'s
``found``): how far the leftovers lie under the bands, stated beside the
verdict so a step that brought a residue near them shows.

**Not-computed is not silent.**  ``None`` means the channel was never
asked for; a mode that is genuinely inactive is a different statement
about the world, and the rug in the Results view colours them
differently.  Every function here keeps the two apart.

TRAVELS in ``mb_vibration.pyz`` beside each call of a SIESTA vibration
and in ``mb_pyscf.pyz`` beside the PySCF script (`runwrap.members`,
`engines/vibration-siesta-run.md` § 3), so it imports its fellow members two
ways -- the one reading of a number (`units.finite_number`) and the km/mol
prefactor's one home (`constants`) -- and nothing else of molbuilder.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# TWO WAYS, because this module travels beside the job (see the header).
try:                                        # inside molbuilder
    from ..units import finite_number, given_words
except ImportError:                         # beside a job, in a bundle
    from units import (  # type: ignore[no-redef]
        finite_number, given_words)
try:                                        # inside molbuilder
    from ..constants import IR_KM_MOL_PER_D2_A2_AMU
except ImportError:                         # beside a job, in a bundle
    from constants import IR_KM_MOL_PER_D2_A2_AMU  # type: ignore[no-redef]

#: THE RULE'S SHARE BY DEFAULT (the rule, above) -- the stored classes'
#: always, and the verdicts' where the person asks none: this one because it
#: lies between where the residue sits and where the weakest real bands do,
#: on every run `engines/vibration.md` § 6.6 states.
DEFAULT_ACTIVITY_SHARE = 1e-4

#: HOW WIDE THE WIDEST GAP HAS TO BE to be named a gap (:data:`FOUND_GAP`)
#: -- information, never deciding.  Below two decades the strengths step
#: down with nothing that reads as a boundary between bands and leftovers:
#: water's widest gap is 0.7 decades, among three bands.
MIN_GAP_DECADES = 2.0

#: AND WHERE ITS MIDDLE MAY LIE, a share of the strongest: a widest gap
#: whose middle lies above a thousandth sits between two bands
#: (:data:`FOUND_GAP_TOO_HIGH`) -- too high to be taken as the line between
#: bands and leftovers.
MAX_GAP_MIDDLE_FRACTION = 1e-3

#: DOES THIS CHANNEL CONTAIN A BAND AT ALL?
#:
#: The relative rule discriminates within a channel, but it cannot tell
#: a channel full of bands from a channel full of dust: given only
#: residue it takes the largest residue as "the strongest band" and
#: promotes every mode to active.  That is not hypothetical -- a
#: homonuclear diatomic has one mode and no dipole derivative, so its
#: entire IR channel is residue.
#:
#: Deciding THAT question is the one place a unit-bearing threshold is
#: unavoidable, so each channel carries its own, set where a band stops
#: being observable rather than where the arithmetic gets small:
#:   * IR:    km/mol.  Weak-but-real bands run 0.1-1; nothing at 1e-3 is
#:            measurable.
#:   * Raman: Å⁴/amu.  Same reasoning on the Placzek scale.
#: Used ONLY as a presence gate.  Discrimination between modes stays
#: relative, so the floors never have to be re-derived per basis or
#: functional -- only re-checked if the units ever change.
CHANNEL_PRESENT_FLOOR_IR_KM_MOL = 1e-3
CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU = 1e-3

#: Activity classes, in the order the Results rug lists them.
CLASS_BOTH = "both"
CLASS_IR_ONLY = "ir-only"
CLASS_RAMAN_ONLY = "raman-only"
CLASS_SILENT = "silent"
#: At least one channel was not computed, so the mode cannot be placed.
CLASS_PARTIAL = "partial"


#: WHAT THE WIDEST GAP AMONG A CHANNEL'S STRENGTHS IS (:class:`ChannelCut`'s
#: ``found``), in the words a view states it by (`engines/vibration.md`
#: § 6.6) -- information beside the verdict: at least
#: :data:`MIN_GAP_DECADES` wide with its middle at or below
#: :data:`MAX_GAP_MIDDLE_FRACTION` of the strongest; none that wide; the
#: widest's middle above that share; fewer than two strengths above zero;
#: no band, the strongest at or below the channel's floor; and no real
#: mode's strength computed -- nothing yet to judge by, or every mode
#: computed imaginary.
FOUND_GAP = "gap"
FOUND_NO_GAP = "no gap"
FOUND_GAP_TOO_HIGH = "gap too high"
FOUND_ONE_STRENGTH = "one strength"
FOUND_NO_BAND = "no band"
FOUND_NO_REAL_STRENGTH = "no real strength"
#: ...every one of them, in that order: the list a file names them by
#: (`spectra.raman`'s ``/verdict``).
FOUND_WORDS = (FOUND_GAP, FOUND_NO_GAP, FOUND_GAP_TOO_HIGH,
               FOUND_ONE_STRENGTH, FOUND_NO_BAND, FOUND_NO_REAL_STRENGTH)


@dataclass(frozen=True)
class _WidestGap:
    """The widest gap among a channel's ratios to its strongest: ``found``
    one of the first four ``FOUND_*``; its width in decades and the two
    ratios it lies between, ``None`` with fewer than two ratios above
    zero."""
    found: str
    decades: Optional[float]
    upper: Optional[float]
    lower: Optional[float]


def _widest_gap(ratios: Sequence[float]) -> _WidestGap:
    """THE WIDEST GAP between consecutive ratios on a log scale, named by
    :data:`MIN_GAP_DECADES` and :data:`MAX_GAP_MIDDLE_FRACTION`."""
    finite = sorted((r for r in ratios if r > 0.0), reverse=True)
    if len(finite) < 2:
        return _WidestGap(FOUND_ONE_STRENGTH, None, None, None)
    logs = [math.log10(r) for r in finite]
    widest, at = 0.0, 0
    for i in range(len(logs) - 1):
        gap = logs[i] - logs[i + 1]
        if gap > widest:
            widest, at = gap, i
    upper, lower = finite[at], finite[at + 1]
    if widest < MIN_GAP_DECADES:
        found = FOUND_NO_GAP
    elif 10.0 ** ((logs[at] + logs[at + 1]) / 2.0) > MAX_GAP_MIDDLE_FRACTION:
        found = FOUND_GAP_TOO_HIGH
    else:
        found = FOUND_GAP
    return _WidestGap(found, widest, upper, lower)


def _strongest_real(values: Sequence[Optional[float]],
                    real: Sequence[bool]) -> Optional[float]:
    """THE REFERENCE every share of a channel is taken against -- the
    strongest computed value among the modes whose frequency is real, an
    imaginary mode never the reference (`science/vibrational-optical-
    response.md` § 2.3); ``None`` with no real mode computed.  The verdict's
    and the ranking's one answer (:func:`channel_cut`,
    :meth:`ChannelCut.relative`)."""
    if len(real) != len(values):
        raise ValueError(f"{len(values)} values but {len(real)} real-mode "
                         f"flags -- one of each per mode, in mode order")
    return max((abs(v) for v, r in zip(values, real)
                if r and v is not None), default=None)


@dataclass(frozen=True)
class ChannelCut:
    """WHAT THE RULE DID ON ONE CHANNEL (`engines/vibration.md` § 6.6) --
    the verdicts, the line they were given by and the widest gap beside it,
    one answer:

    ``found``        what the widest gap among the strengths is, one of
                     :data:`FOUND_WORDS` -- information, never deciding;
                     :data:`FOUND_NO_BAND` where the channel holds none,
                     :data:`FOUND_NO_REAL_STRENGTH` where no real mode's
                     strength is computed to judge by;
    ``strongest``    the strongest real mode's value, ``None`` with none
                     computed;
    ``share``        the share of the strongest the line is, as asked --
                     the person's, or the stored classes'
                     :data:`DEFAULT_ACTIVITY_SHARE`;
    ``cut``          the line, in the channel's unit: a value above it is
                     active -- ``share`` times the strongest, under no band
                     the band floor itself, ``None`` with no real strength
                     to draw it from;
    ``widest_gap_decades``, ``above_gap``, ``below_gap``
                     the widest gap between neighbouring values on a log
                     scale and the two values it lies between, ``None``
                     with fewer than two values above zero, no band, or no
                     real strength;
    ``active``       each value's verdict, ``None`` where it was not
                     computed or no real strength judges it;
    ``computed``     whether any mode's value was computed at all -- a
                     channel none states is not computed, which is not the
                     same statement as no real strength (:meth:`band`)."""
    found: str
    strongest: Optional[float]
    share: float
    cut: Optional[float]
    widest_gap_decades: Optional[float]
    above_gap: Optional[float]
    below_gap: Optional[float]
    active: Tuple[Optional[bool], ...]
    computed: bool

    @property
    def holds_a_band(self) -> bool:
        """Whether the strongest real mode's value lies above the band
        floor -- the verdicts and the ranking are shares of it only
        then."""
        return self.found not in (FOUND_NO_BAND, FOUND_NO_REAL_STRENGTH)

    def band(self) -> Optional[Dict[str, object]]:
        """THE CHANNEL'S BAND AS A PAGE IS ANSWERED -- whether it holds one
        and the rule's word for what it found (`web/spectra.md` § 3): what a
        chart's lane draws by, judging no floor of its own; ``None`` for a
        channel no mode states a value in -- not computed, which the lane
        says as such."""
        if not self.computed:
            return None
        return {"holds_a_band": self.holds_a_band, "found": self.found}

    def relative(self, values: Sequence[Optional[float]]
                 ) -> List[Optional[float]]:
        """EACH VALUE OVER THE STRONGEST REAL MODE'S -- the one ranking every
        view of a channel gives (`engines/vibration.md` § 6.6), on the values
        this cut was drawn on: ``None`` for a value not computed, and for
        every one where the channel holds no band (:attr:`holds_a_band`)."""
        if len(values) != len(self.active):
            raise ValueError(f"{len(values)} values for a cut drawn on "
                             f"{len(self.active)}")
        if not self.holds_a_band:
            return [None] * len(values)
        return [None if v is None else v / self.strongest for v in values]

    def stated(self, unit_key: str, *, unit: str,
               active_word: str) -> Dict[str, Any]:
        """THE CUT AS A VIEW STATES IT (`engines/vibration.md` § 5.10 ②,
        `engines/vibration-raman.md` § 2) -- one shape for every view's
        ``cut``: the share, the line, the strongest and the two values the
        widest gap lies between, each number's key ending in its unit's
        (``unit_key``: ``a4_amu``, ``km_mol``), the gap's width, and the
        sentence (:func:`cut_words`, ``unit`` and ``active_word`` its
        words)."""
        return {"share": self.share,
                f"cut_{unit_key}": self.cut,
                f"strongest_{unit_key}": self.strongest,
                "widest_gap_decades": self.widest_gap_decades,
                f"above_gap_{unit_key}": self.above_gap,
                f"below_gap_{unit_key}": self.below_gap,
                "words": cut_words(self, unit=unit, active_word=active_word)}


def channel_cut(
    values: Sequence[Optional[float]],
    real: Sequence[bool],
    *,
    present_floor: float,
    activity_share: Optional[float] = None,
) -> ChannelCut:
    """THE ONE DOOR of a channel's verdict -- active or not, per mode, and
    the line it was given by (:class:`ChannelCut`).

    ``values`` is that channel's intensity for every mode, in mode order,
    with ``None`` where it was not computed; ``real`` whether each mode's
    frequency is real; ``present_floor`` the channel's band floor, in its
    unit (``CHANNEL_PRESENT_FLOOR_*``); ``activity_share`` the share of the
    strongest the line is -- the person's, or the stored classes'
    :data:`DEFAULT_ACTIVITY_SHARE` -- by the one name every door takes it
    by, read here by the one reader (:func:`read_share`: unsaid, ``None``,
    the default), so a script asking the rule directly is held to it as
    every door is.  With no real
    mode's value computed there is nothing to judge by -- no verdict, no
    line.  A channel whose
    strongest real value (:func:`_strongest_real`) is at or below
    ``present_floor`` has no band -- every computed mode inactive, there is
    nothing to be a share of; otherwise a mode is active when its value
    lies above ``share`` times that strongest.  The widest gap among the
    values is stated beside the verdict (:func:`_widest_gap`).  A view asks
    it once and ranks from it (:meth:`ChannelCut.relative`); the classes
    are its verdicts (:func:`classify_modes`) -- so the
    cut a view states and the cut it judged by are one."""
    share = read_share(activity_share)
    strongest = _strongest_real(values, real)
    computed = any(v is not None for v in values)
    if strongest is None:
        # Nothing real to judge by -- an imaginary mode is never the
        # reference, so its value alone draws no line.
        return ChannelCut(
            found=FOUND_NO_REAL_STRENGTH, strongest=None, share=share,
            cut=None,
            widest_gap_decades=None, above_gap=None, below_gap=None,
            active=tuple(None for _ in values), computed=computed)
    if strongest <= present_floor:
        # No band in this channel -- every computed entry is residue.
        # Taking the largest residue as the reference would turn a
        # molecule with NO allowed transitions into one where every mode
        # is allowed.
        return ChannelCut(
            found=FOUND_NO_BAND, strongest=strongest, share=share,
            cut=float(present_floor), widest_gap_decades=None,
            above_gap=None, below_gap=None,
            active=tuple(None if v is None else False for v in values),
            computed=computed)
    gap = _widest_gap([abs(v) / strongest for v in values if v is not None])
    cut = share * strongest
    return ChannelCut(
        found=gap.found, strongest=strongest, share=share, cut=cut,
        widest_gap_decades=gap.decades,
        above_gap=None if gap.upper is None else gap.upper * strongest,
        below_gap=None if gap.lower is None else gap.lower * strongest,
        active=tuple(None if v is None else bool(abs(v) > cut)
                     for v in values),
        computed=computed)


#: A SHARE IN WORDS -- the one table a share is said by: the Raman step's
#: share of a mode's zero-point amplitude (`vibration.raman_step_words`) and the
#: verdict's share of the strongest (:func:`cut_words`) -- each share the
#: pages offer or a person types first, a tenth to a ten-thousandth among
#: them (`engines/vibration.md` § 6.6).
_SHARE_WORDS = {1.0: "the whole", 0.5: "half", 0.25: "a quarter",
                0.1: "a tenth", 1e-2: "a hundredth", 1e-3: "a thousandth",
                1e-4: "a ten-thousandth"}


def share_words(fraction: float) -> str:
    """A share in words, by :data:`_SHARE_WORDS`; any other as its
    number."""
    return _SHARE_WORDS.get(float(fraction), f"{float(fraction):g}")


def read_share(raw: Any, *, spell=str) -> float:
    """THE SHARE A PERSON ASKS THE VERDICTS AT -- ``activity_share``, the
    one reader every door that takes it asks (`engines/vibration.md` § 6.6:
    the load door, a script's infrared and Raman views and the stored
    classes at another share, the export and the rule's own door,
    :func:`channel_cut`): absent (``None``), :data:`DEFAULT_ACTIVITY_SHARE`;
    one real number strictly between 0 and 1 -- numpy's among them, by the
    one reading of a number (`units.finite_number`) -- as a float;
    anything else, a truth value and text among them, refused by name,
    saying what a share is (``ValueError``) -- the name as the door's caller
    wrote it (``spell``: the export's ``--activity-share`` on the command
    line; ``str``, the name itself, by default)."""
    if raw is None:
        return DEFAULT_ACTIVITY_SHARE
    share = finite_number(raw)
    if share is None or not 0.0 < share < 1.0:
        raise ValueError(
            f"{spell('activity_share')} is a share of the strongest real "
            f"mode's strength, between 0 and 1 -- "
            f"{share_words(DEFAULT_ACTIVITY_SHARE)} by default -- not "
            f"{given_words(raw)}")
    return share


def value_words(x: float) -> str:
    """A STRENGTH IN WORDS -- exactly three significant figures, a zero that
    is one of them kept (the user, 2026-11-30: "True three figures"): 38.98
    as ``39.0``, 999.6 as ``1.00e+03``, 0.00016 as ``0.000160``, 123.4 as
    ``123`` -- the one wording the cut's sentence (:func:`cut_words`) and
    every strength a page shows beside its mark (:func:`words_beside`) write
    a channel's numbers in."""
    said = f"{x:#.3g}"
    return said[:-1] if said.endswith(".") else said


def words_beside(row: Mapping[str, Any],
                 keys: Sequence[str]) -> Dict[str, Optional[str]]:
    """EACH NUMBER'S WORDS, served beside it -- ``<key>_words`` for each of
    ``keys`` in ``row`` by the one wording (:func:`value_words`), ``None``
    for a number not computed: what a page shows of a number a mark stands
    beside (`web/spectra.md` § 3) -- the load door's modes, the infrared
    and Raman views' (`web/web-api.md`)."""
    return {f"{key}_words": (None if row.get(key) is None
                             else value_words(row[key]))
            for key in keys}


def cut_words(c: ChannelCut, *, unit: str, active_word: str) -> str:
    """THE CUT IN WORDS -- the one sentence a page shows as served
    (`engines/vibration-raman.md` § 2): the line, a share of the strongest, and
    the widest gap among the strengths, or why there is no band.
    ``active_word`` names the verdict (*Raman-active*), ``unit`` the
    channel's."""
    u = f" {unit}" if unit else ""
    if c.found == FOUND_NO_REAL_STRENGTH:
        return "no real mode's strength to judge by"
    if c.found == FOUND_NO_BAND:
        return (f"no band: the strongest, {value_words(c.strongest)}{u}, is "
                f"at or below {value_words(c.cut)}{u} — every mode with a "
                f"strength inactive")
    line = (f"{active_word} above {value_words(c.cut)}{u}, "
            f"{share_words(c.share)} of the strongest")
    if c.found == FOUND_ONE_STRENGTH:
        return (f"{line}; one strength above zero, no gap among the "
                f"strengths to state")
    width = f"{c.widest_gap_decades:.1f} decades"
    pair = (f"{value_words(c.above_gap)} and "
            f"{value_words(c.below_gap)}{u}")
    if c.found == FOUND_NO_GAP:
        return (f"{line}; no gap of {MIN_GAP_DECADES:g} decades separates "
                f"the strengths (the widest, {width}, between {pair})")
    if c.found == FOUND_GAP_TOO_HIGH:
        return (f"{line}; the widest gap among the strengths, {width}, "
                f"between {pair}, has its middle above "
                f"{share_words(MAX_GAP_MIDDLE_FRACTION)} of the strongest — "
                f"too high to be taken as the line between bands and "
                f"leftovers")
    return (f"{line}; the widest gap among the strengths, {width}, lies "
            f"between {pair}")


def classify_mode(ir_active: Optional[bool],
                  raman_active: Optional[bool]) -> str:
    """The rug's colour for one mode.

    ``CLASS_PARTIAL`` whenever either channel is unknown: a mode that is
    Raman-inactive is only "silent" if somebody actually looked at its
    IR, and saying otherwise turns "we did not compute it" into "it is
    not there".
    """
    if ir_active is None or raman_active is None:
        return CLASS_PARTIAL
    if ir_active and raman_active:
        return CLASS_BOTH
    if ir_active:
        return CLASS_IR_ONLY
    if raman_active:
        return CLASS_RAMAN_ONLY
    return CLASS_SILENT


def channel_cuts(
    ir_values: Sequence[Optional[float]],
    raman_values: Sequence[Optional[float]],
    real: Sequence[bool],
    *,
    activity_share: Optional[float] = None,
) -> Dict[str, ChannelCut]:
    """``{"ir": ..., "raman": ...}`` -- each channel's :func:`channel_cut`
    at its own band floor (``CHANNEL_PRESENT_FLOOR_*``) and at
    ``activity_share`` (unsaid, the default), on the values a result's mode
    rows state: asked by :func:`classify_modes` for the classes and by
    `derived.channel_bands` for each stored channel's band.

    The sequences must be in the same mode order and of the same length;
    the caller holds one list of modes, so a mismatch is a bug worth
    raising rather than zipping silently to the shorter one.
    """
    if len(ir_values) != len(raman_values):
        raise ValueError(
            f"channel lengths disagree: {len(ir_values)} IR values vs "
            f"{len(raman_values)} Raman values -- both must be one entry "
            f"per mode, in mode order")
    return {"ir": channel_cut(ir_values, real,
                              present_floor=CHANNEL_PRESENT_FLOOR_IR_KM_MOL,
                              activity_share=activity_share),
            "raman": channel_cut(
                raman_values, real,
                present_floor=CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU,
                activity_share=activity_share)}


def marks_and_class(ir_active: Optional[bool],
                    raman_active: Optional[bool]) -> Dict[str, object]:
    """One mode's ``{ir_active, raman_active, activity_class}`` -- its two
    marks and the class they make (:func:`classify_mode`): the shape every
    mode's verdicts are written and served in -- the stored classes'
    (:func:`classify_modes`) and the load door's for the marks a page shows
    (`web/spectra.md` § 2.1)."""
    return {"ir_active": ir_active, "raman_active": raman_active,
            "activity_class": classify_mode(ir_active, raman_active)}


def classify_modes(
    ir_values: Sequence[Optional[float]],
    raman_values: Sequence[Optional[float]],
    real: Sequence[bool],
    *,
    activity_share: Optional[float] = None,
) -> List[Dict[str, object]]:
    """Per-mode ``{ir_active, raman_active, activity_class}``, ``real``
    whether each mode's frequency is real -- each channel's verdicts at its
    own floor and at ``activity_share`` (unsaid, the default;
    :func:`channel_cuts`), and the class they make (:func:`marks_and_class`)."""
    cuts = channel_cuts(ir_values, raman_values, real,
                        activity_share=activity_share)
    return [marks_and_class(i, r)
            for i, r in zip(cuts["ir"].active, cuts["raman"].active)]


def ir_strength_km_mol(dmu_dq_debye: Sequence[float],
                       direction: Optional[Sequence[float]] = None) -> float:
    """A MODE'S INFRARED STRENGTH, in km/mol, from its dipole change
    dmu/dQ in D/(Å·amu½) -- the one formula, asked by the PySCF
    script for each mode and by a result's infrared view
    (`spectra.infrared`): with no ``direction``, the orientation average
    ``K |dmu/dQ|^2``, a tumbling molecule's; along a unit ``direction``,
    ``3 K (e . dmu/dQ)^2``, a molecule held in one orientation
    (`science/vibrational-optical-response.md` § 2.3) -- ``K`` the km/mol
    prefactor's one home (`constants.IR_KM_MOL_PER_D2_A2_AMU`)."""
    v = [float(x) for x in dmu_dq_debye]
    if direction is None:
        return IR_KM_MOL_PER_D2_A2_AMU * sum(x * x for x in v)
    along = sum(float(e) * x for e, x in zip(direction, v))
    return 3.0 * IR_KM_MOL_PER_D2_A2_AMU * along * along


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.constants", "molbuilder.units")
