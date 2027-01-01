"""THE RAMAN OF A SIESTA VIBRATION, AT A LASER -- derived on request from the
optical calls' eps2 (`engines/vibration-raman.md` § 2;
`science/vibrational-optical-response.md` § 3, § 3.2a; every name its data file
holds, `model/datafiles.md` § 9.4).

MODULE  spectra.raman (L2; numpy, the optical calls' data file, the variable
        record, the activity rule, the one reading of a number
        (`units`), a point's words (`runpoints`), an optical call's
        side and a mode's states' one order (`siesta.vibration_phases`), the
        modes a citation computed, by its run's call states
        (`results.modes_computed`), where its Raman phase stands
        (`results.phases_of`), the weights file's name (`runfiles`),
        and from `vibration` the Raman
        step in words, the modes computed its rule could not take, a mode's
        largest move and the degenerate sets with their totals)
ROLE    :func:`raman_view` -- the one derivation: each frame's eps2, the spin
        channels summed, broadened to the width asked (:func:`spreader`),
        its real part by Kramers-Kronig at the laser and static
        (:func:`eps1_minus_one`), the polarizability -- complex at the laser,
        its imaginary part the spectrum itself there (:func:`eps2_at`) --
        and per mode computed dalpha/dQ and R(e) = |dalpha/dQ|^2, ranked, each
        mode's verdict by the one relative rule (`activity.channel_cut`) at
        the share asked and the cut it took, the step each mode was pushed
        by and how far it moved its most-moving atom -- of the run's whole
        spectra, or cut lower; :func:`judged_raman` -- a Raman column judged
        once, the view's and the table across the stages'; :func:`cut_estimate`
        -- each mode's strength read again with the spectra cut at three
        shares of the run's cutoff, or why that says nothing
        (`engines/vibration-raman.md` § 3); :func:`raman_view_of`
        -- the same from a result on disk and the data file it cites, the
        files named with their sha256; :func:`read_ask` -- what a page or a script asks;
        :func:`raman_data_bytes` / :func:`read_raman_data` -- the view as
        ``<label>.raman.nc``, an export's (`model/datafiles.md` § 1)
USED-BY the load door (`web/blueprints/spectra.py`), the export
        (`spectra.export`), the table across the stages
        (`spectra.raman_stages`), `postprocess`, the Methods paragraph's
        width (`spectra.methods`)

**Nothing derived is written into the calculation**: the result keeps a
SIESTA mode's Raman activity null, and the view is served beside it.

**The broadening is SIESTA's own Gaussian**, ``exp(-((e - w)/s)^2) /
(sqrt(pi) s)`` with ``s`` its ``Optical.Broaden`` (`Src/optical.F`; its
full width at half height is ``2 sqrt(ln 2) s``): two of them make one of
width ``sqrt(s1^2 + s2^2)``, so a wider view is the run's spectrum spread
once more by ``sqrt(s^2 - s_run^2)`` -- exact for a transition a few widths
inside the stored grid (`engines/vibration-siesta-run.md` § 11).  Near zero it
is not: SIESTA keeps only the part of each Gaussian above zero, and that lost
part is not spread.

**At the laser the polarizability is complex** -- its real part from
Kramers-Kronig, its imaginary part ``V/4pi eps2`` -- and the strength is the
squared modulus of its change, ``R = (dalpha1/dQ)^2 + (dalpha2/dQ)^2``
(Gillet, Giantomassi & Gonze, PRB 88, 094305 (2013), Eqs. 1, 4): off any
transition ``eps2`` is zero at the laser and ``R`` is the real part's alone.
The static value is the real part's, as ``eps2`` is zero at zero frequency.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..constants import HC_EV_NM
from ..units import (UNIT_ON_A_PAGE, energy_words, finite_number,
                     given_words)
from ..persist import RESULT_WRITTEN_BY, Family, FileRefused, KeyChange
from ..runpoints import DONE, ENDED_WORDS, NOT_ENDED
from ..siesta.vibration_phases import MODE_STATE_ORDER, SIDE_WORDS
from .activity import (DEFAULT_ACTIVITY_SHARE,
                       CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU, FOUND_WORDS,
                       channel_cut, read_share, share_words, words_beside)
from .results import (PHASE_COMPLETE, PHASE_NOT_REQUESTED,
                      ROUTE_FINITE_DIFFERENCE, ROUTE_NONE, ROUTE_OPTICAL,
                      modes_computed, phases_of)
from ..runfiles import RAMAN_ORDER_FILE
from ..vibration import (DegenerateSet, degenerate_set_totals,
                         modes_the_step_could_not_take, outermost_move_ang,
                         raman_step_words)

#: The view's data file, written only by an export (`model/datafiles.md` § 1).
RAMAN_SCHEMA = "molbuilder/raman-view@6"
#: WHAT THE VIEW'S FILE'S READER DECLARES OF IT (`execution/job-contracts.md`
#: § 6.1b), read by the one door (`ncdata.read_file`): its own floor, version
#: 5 (molbuilder 2.92.0) -- no layout change: before it a view held no
#: verdict and no Raman step, both worked out from what it holds, and a
#: view is an export, written again in a moment rather than worked out on
#: read; and the share its verdict was cut at, which a view before
#: version 6 states none of: the default, the only share there was.
FAMILY = Family.of(
    RAMAN_SCHEMA, stated_in="attrs", written_by_key=RESULT_WRITTEN_BY,
    oldest=5, oldest_way="export the view again",
    oldest_why="when its verdict and its Raman step were added, which an "
               "export writes in a moment",
    changes=(KeyChange(
        path=("groups", "verdict", "variables", "share"), since=6,
        absent=True,
        read=lambda _none, _file: {"dims": (), "attrs": {},
                                   "data": DEFAULT_ACTIVITY_SHARE},
        held="its verdict was cut at the default share, the only one there "
             "was",
        read_words=f"read as {share_words(DEFAULT_ACTIVITY_SHARE)}"),))

#: What a page or a script asks (:func:`read_ask`).
ASK_KEYS = ("laser_nm", "broaden_ev")

#: The exported view's file, after the label (`model/datafiles.md` § 1).
RAMAN_FILE = ".raman.nc"

#: THE ATTRIBUTES THE VIEW'S FILE HOLDS AS RECORDS (`model/datafiles.md` § 2;
#: § 9.4 marks each **record**): the one list they are written as JSON text
#: by (`ncdata.json_attrs`) and read back by.
RECORD_ATTRS = ("direction", "spins", "derived_from")

#: THE VERDICT'S WORD, the unit it says its cut in (`activity.cut_words`).
ACTIVE_WORD = "Raman-active"
UNIT_WORDS = UNIT_ON_A_PAGE["angstrom^4/amu"]

#: How far SIESTA spreads one transition, in its widths (`Src/optical.F`:
#: ``wi = ediff - 20*smooth``) -- the kernel's reach here too.
_KERNEL_REACH = 20.0

#: What the view is, in words -- the data file's title.
WHAT = ("the Raman strengths of a SIESTA vibration's modes computed at a "
        "laser, derived from its optical calls' eps2 (independent states, "
        "no local field): each frame's spectrum, its spin channels summed, "
        "broadened to the width asked -- SIESTA's Optical.Broaden "
        "convention, a Gaussian exp(-(E/s)^2) of s = broaden_ev, its full "
        "width at half height 2 sqrt(ln 2) s -- its real part by "
        "Kramers-Kronig at the laser's photon energy and at zero; the "
        "polarizability alpha = V/4pi (eps - 1) of the cell of volume "
        "cell_volume_ang3, complex at the laser (its imaginary part V/4pi "
        "eps2); dalpha/dQ = [alpha(+dQ) - alpha(-dQ)] / 2dQ and the strength "
        "R = |dalpha/dQ|^2 for light along direction -- a strength, not an "
        "intensity: no laser-frequency or temperature factor")


class RamanError(ValueError):
    """The view cannot be derived -- the message names what the result or
    the ask lacks, ready to surface verbatim.  ``key`` names the value of
    the ask it refuses, as an ask sends it -- ``laser_nm``, ``broaden_ev``
    or a script's ``cut_ev`` -- so the load route says which one it was and
    the page puts that one back alone (`web/spectra.md` § 7); ``None`` for a
    refusal
    of no one value: an ask refused whole, a result or a file the view
    cannot read."""

    def __init__(self, *args, key: Optional[str] = None):
        super().__init__(*args)
        self.key = key


class RamanDataUnreadable(RamanError, FileRefused):
    """A DATA FILE THE VIEW READS THAT DOES NOT READ -- the optical data
    file's settings stating no width, its structure no cell volume, the one
    a result cites not beside it, a Raman view below its floor
    (:data:`FAMILY`): a file its reader cannot read, carrying the mark the
    two edges say (`persist.FileRefused`, `execution/job-contracts.md`
    § 6.1).
    An ask the view refuses, or a result whose route has no optical part,
    carries none."""


# --------------------------------------------------------------------- #
#  The numbers                                                           #
# --------------------------------------------------------------------- #

def photon_energy_ev(laser_nm: float) -> float:
    """A laser's photon energy in eV, ``hc / lambda``."""
    return HC_EV_NM / float(laser_nm)


def width_words(ev: float) -> str:
    """A width as it is shown, eV: six significant digits, rounded UP, so
    the run's own width typed back as shown is never narrower than the
    run's -- which :func:`spreader` refuses.  Served with every view
    (:meth:`RamanView.to_wire`), which the page shows as written."""
    x = float(ev)
    s = f"{x:.6g}"
    if float(s) < x:
        s = f"{float(s) + 10 ** (math.floor(math.log10(x)) - 5):.6g}"
    return s


def spreader(energies: Sequence[float], run_ev: float, width_ev: float):
    """The spread from ``run_ev`` to ``width_ev`` on the uniform grid
    ``energies``, built once for every frame of a view: a function of a
    spectrum -- the spectrum itself when the two widths are one, else its
    convolution with SIESTA's Gaussian of ``sqrt(width^2 - run^2)``.  A
    width below the run's is refused, naming the run's -- the narrowest
    there is -- the width asked said as given, so it never reads as the
    run's own shown rounded."""
    if math.isclose(width_ev, run_ev, rel_tol=1e-9, abs_tol=1e-12):
        return lambda y: np.array(y, dtype=float)
    if width_ev < run_ev:
        raise RamanError(
            f"a broadening of {width_ev!r} eV is narrower than the run's own, "
            f"{width_words(run_ev)} eV (Optical.Broaden) -- the narrowest "
            f"there is")
    e = np.asarray(energies, dtype=float)
    s = math.sqrt(width_ev ** 2 - run_ev ** 2)
    de = float(e[1] - e[0])
    full = int(math.ceil(_KERNEL_REACH * s / de))
    # NO FURTHER THAN THE GRID: an offset past it never reaches the kept
    # slice, whatever width is typed.
    reach = min(full, e.size - 1)
    x = np.arange(-reach, reach + 1) * de
    kernel = np.exp(-(x / s) ** 2)
    # THE WHOLE GAUSSIAN SUMS TO ONE: uncut, its own sum on the grid -- a
    # width a hair above the run's, narrower than one step, is the spectrum
    # itself; cut by the grid, the whole Gaussian's, so the weight beyond
    # the grid stays beyond it.  What lies within a few widths of the
    # grid's ends is spread against nothing beyond them (the module's
    # docstring).
    kernel /= (kernel.sum() if reach == full
               else math.sqrt(math.pi) * s / de)
    from scipy.signal import fftconvolve

    def spread(y):
        # BY FFT: a direct sum is minutes on a junction's frames at a wide
        # width; the transform gives the same numbers to rounding.
        y = np.asarray(y, dtype=float)
        return fftconvolve(y, kernel, mode="full")[reach:reach + y.size]
    return spread


def _spline(energies: np.ndarray, eps2: np.ndarray):
    """The stored spectrum between its grid points: a cubic spline through
    them -- what the spectrum's value and slope at a laser are read from."""
    from scipy.interpolate import CubicSpline
    return CubicSpline(energies, eps2)


def _inside(energies: np.ndarray, omega_ev: float) -> None:
    a, b = float(energies[0]), float(energies[-1])
    if not a < omega_ev < b:
        raise RamanError(
            f"the laser's photon energy, {omega_ev:.4f} eV, is outside the "
            f"stored spectrum's {a:g}-{b:g} eV")


def eps2_at(energies: Sequence[float], eps2: Sequence[float],
            omega_ev: float) -> float:
    """``eps2(omega)``, the stored spectrum at a photon energy between its
    grid points (:func:`_spline`); an ``omega`` outside the grid refused."""
    e = np.asarray(energies, dtype=float)
    _inside(e, omega_ev)
    return float(_spline(e, np.asarray(eps2, dtype=float))(omega_ev))


def eps1_minus_one(energies: Sequence[float], eps2: Sequence[float],
                   omega_ev: float) -> float:
    """``eps1(omega) - 1`` by Kramers-Kronig over the stored spectrum,

    ``(2/pi) P int w' eps2(w') / (w'^2 - omega^2) dw'``,

    the trapezoid on the grid up to its last energy.  At ``omega`` 0 the
    static one, ``(2/pi) int eps2(w')/w' dw'`` from the grid's first energy
    above zero; else the principal value, split as ``(1/pi)[P int
    eps2/(w' - omega) + int eps2/(w' + omega)]`` and the pole taken out:
    ``int (eps2 - eps2(omega))/(w' - omega) + eps2(omega) ln((b - omega)/
    (omega - a))`` -- the value and the slope at ``omega`` the spline's
    (:func:`_spline`), so what is left has no pole for the trapezoid, at a
    grid point or between two.  An ``omega`` outside the grid is
    refused."""
    e = np.asarray(energies, dtype=float)
    y = np.asarray(eps2, dtype=float)
    if omega_ev == 0.0:
        keep = e > 0.0
        return float(2.0 / math.pi * np.trapezoid(y[keep] / e[keep], e[keep]))
    _inside(e, omega_ev)
    a, b = float(e[0]), float(e[-1])
    spline = _spline(e, y)
    at = float(spline(omega_ev))
    near = np.isclose(e, omega_ev, rtol=0.0, atol=1e-12)
    diff = np.where(near, 1.0, e - omega_ev)
    pole = np.where(near, float(spline(omega_ev, 1)), (y - at) / diff)
    principal = (float(np.trapezoid(pole, e))
                 + at * math.log((b - omega_ev) / (omega_ev - a)))
    regular = float(np.trapezoid(y / (e + omega_ev), e))
    return (principal + regular) / math.pi


def polarizability_a3(volume_a3: float, eps1m1: float) -> float:
    """``alpha = V/4pi (eps1 - 1)`` in Angstrom^3 -- the cell's
    polarizability volume along the light's direction."""
    return volume_a3 / (4.0 * math.pi) * eps1m1


# --------------------------------------------------------------------- #
#  The view                                                              #
# --------------------------------------------------------------------- #

@dataclass(frozen=True)
class RamanMode:
    """One mode's Raman, at the laser and static -- ``None`` where
    a side is not done, ``why`` saying which.  Keyed as the result keys its
    modes, and the infrared view its own: ``index_1based``."""
    index_1based: int
    frequency_cm1: float
    dq_amu12_ang: float
    dalpha_dq_static_a2_per_amu12: Optional[float]
    #: the change at the laser, complex: its real part and its imaginary
    #: part, the spectrum's own change there
    dalpha_dq_laser_real_a2_per_amu12: Optional[float]
    dalpha_dq_laser_imag_a2_per_amu12: Optional[float]
    strength_static_a4_amu: Optional[float]
    #: ``|dalpha/dQ|^2`` at the laser, the two parts' squares summed
    strength_laser_a4_amu: Optional[float]
    #: the laser's strength over the strongest real mode's; ``None`` when
    #: the strongest is at or below the Raman channel's band floor, or with
    #: no real mode's strength
    relative: Optional[float]
    state: str
    why: str
    #: how far the mode's two frames push its most-moving atom, Å:
    #: ``dQ max_k |L_k|``
    largest_move_ang: float
    #: the verdict on the strength at the laser by the one relative rule
    #: (`activity.channel_cut`) at the share asked; ``None`` with a side not
    #: done, or with no real mode's strength to judge by
    raman_active: Optional[bool]


@dataclass(frozen=True)
class RamanView:
    """What :func:`raman_view` answers."""
    laser_nm: float
    photon_energy_ev: float
    broaden_ev: float
    run_broaden_ev: float
    direction: Tuple[float, float, float]
    #: the direction's axis by name, ``""`` for any other
    #: (`spectra.infrared.direction_name`)
    direction_name: str
    #: the direction in words -- its axis by name, else the unit vector --
    #: the one way every view names it (`spectra.infrared.direction_words`)
    direction_words: str
    delta_ang: float
    alpha_static_a3: Optional[float]
    alpha_laser_real_a3: Optional[float]
    alpha_laser_imag_a3: Optional[float]
    modes: Tuple[RamanMode, ...]
    #: the reference structure's cell volume ``V`` in ``alpha = V/4pi (eps
    #: - 1)``, Angstrom^3
    cell_volume_a3: float
    #: the spin channels the spectrum was summed over
    spins: Tuple[str, ...]
    #: the run the optical calls were computed in, the engine that computed
    #: them (its name, the result's) and its version
    run: str
    engine: str
    engine_version: str
    #: each file the view was derived from, ``{name, sha256}``
    derived_from: Tuple[Dict[str, str], ...]
    #: the Raman step the optical calls were pushed by, ``{rule,
    #: zero_point_fraction}`` (the result's ``optical.step``), and in words
    #: (`vibration.raman_step_words`)
    step: Dict[str, Any]
    step_words: str
    #: the cut the verdicts were given by (`activity.ChannelCut`) -- the
    #: share asked among it -- in the view's keys, and its sentence
    #: (`activity.cut_words`)
    cut: Dict[str, Any]
    #: whether the strengths at the laser hold a band, and the rule's word
    #: for what it found -- ``None`` with no strength computed yet
    #: (`activity.ChannelCut.band`) -- what the chart's
    #: lane draws by
    band: Optional[Dict[str, Any]]
    #: what the door that read the result says of what it read, a sentence
    #: each -- the run a folder path was read as (`postprocess.raman_view`);
    #: ``()`` for a result named by its file.  Not on the wire: the page
    #: always names a run's own file.
    said: Tuple[str, ...] = ()
    #: the result's degenerate sets (§ 4.5) -- what
    #: :attr:`degenerate_set_totals` sums over; not on the wire
    degenerate_sets: Tuple[DegenerateSet, ...] = ()
    #: the energy the run's spectra were cut at, eV (:func:`raman_view`'s
    #: ``cut_ev``); ``None``, the run's own spectrum, uncut
    spectra_cut_ev: Optional[float] = None

    @property
    def degenerate_set_totals(self) -> Tuple[Tuple[Tuple[int, ...], float],
                                             ...]:
        """Each degenerate set's strength at the laser, Å⁴/amu, its members'
        summed -- ``((modes, Å⁴/amu), ...)``, the same in every turn of the set
        (`vibration.degenerate_set_totals`); a set a member of which the
        view does not state left out."""
        return degenerate_set_totals(
            {m.index_1based: m.strength_laser_a4_amu for m in self.modes},
            self.degenerate_sets)

    def to_wire(self) -> Dict[str, Any]:
        return {"laser_nm": self.laser_nm,
                "photon_energy_ev": self.photon_energy_ev,
                "broaden_ev": self.broaden_ev,
                "run_broaden_ev": self.run_broaden_ev,
                # THE WIDTHS AS SHOWN, by the one rule (:func:`width_words`).
                "broaden_words": width_words(self.broaden_ev),
                "run_broaden_words": width_words(self.run_broaden_ev),
                "direction": list(self.direction),
                "direction_name": self.direction_name,
                "direction_words": self.direction_words,
                "delta_ang": self.delta_ang,
                "alpha_static_a3": self.alpha_static_a3,
                "alpha_laser_real_a3": self.alpha_laser_real_a3,
                "alpha_laser_imag_a3": self.alpha_laser_imag_a3,
                "cell_volume_a3": self.cell_volume_a3,
                "spins": list(self.spins),
                "run": self.run, "engine_version": self.engine_version,
                "derived_from": [dict(d) for d in self.derived_from],
                "step": dict(self.step), "step_words": self.step_words,
                "spectra_cut_ev": self.spectra_cut_ev,
                "cut": dict(self.cut),
                "band": None if self.band is None else dict(self.band),
                # EACH STRENGTH AS SHOWN, by the one wording the cut's
                # sentence writes its numbers in (`activity.words_beside`).
                "modes": [{**m.__dict__, **words_beside(
                    m.__dict__, ("strength_laser_a4_amu",
                                 "strength_static_a4_amu"))}
                          for m in self.modes]}


def _run_optical_ev(optical: Mapping[str, Any], field: str, keyword: str,
                    what: str) -> float:
    """AN OPTICAL SETTING THE RUN COMPUTED WITH, eV: the optical deck's
    ``keyword``, as the data file's ``/settings`` keeps every optical
    keyword its writer read off the deck, read again by the deck's reader
    (`parse.fdf.parse_fdf_params`, its ``field``) with its rule for an
    energy's unit.  The deck's own text is not re-read: its coordinates come
    from a file beside it (``%block ... < coordinates.fdf``), which text
    alone cannot give.  A deck stating none is refused -- every optical deck
    molbuilder writes states it, and ``what`` cannot be said otherwise."""
    from ..parse.fdf import parse_fdf_params
    from ..units import energy_ev
    settings = optical.get("settings") or {}
    stated = "\n".join(f"{key} {value}" for key, value
                       in (settings.get("keywords") or {}).items()
                       if isinstance(value, str))
    ry = getattr(parse_fdf_params(stated, source="the optical data file's "
                                  "settings"), field)
    if ry is None:
        raise RamanDataUnreadable(
            f"the optical deck the data file keeps states no {keyword} "
            f"-- {what} cannot be said")
    return energy_ev(ry, "Ry")


def run_broaden_ev(optical: Mapping[str, Any]) -> float:
    """The run's own width, eV: the optical deck's ``Optical.Broaden``
    (:func:`_run_optical_ev`)."""
    return _run_optical_ev(optical, "optical_broaden_ry", "Optical.Broaden",
                           "the run's width")


def run_cutoff_ev(optical: Mapping[str, Any]) -> float:
    """The run's own cutoff, eV -- the largest gap its optical calls summed a
    pair of states to: the optical deck's ``Optical.Energy.Maximum``
    (:func:`_run_optical_ev`), what a view's spectra may be cut below
    (:func:`raman_view`'s ``cut_ev``; `engines/vibration-raman.md` § 3)."""
    return _run_optical_ev(optical, "optical_energy_max_ry",
                           "Optical.Energy.Maximum", "the run's cutoff")


def _cell_volume_a3(optical: Mapping[str, Any]) -> float:
    """The reference structure's cell volume, Angstrom^3, through the
    cell's one door (`cell.resolve`); a box with no volume is refused --
    every polarizability would be zero."""
    from ..cell import resolve
    from ..structure import Structure
    box = resolve(Structure.from_dict(optical["structure"]))
    if box.unresolvable or not box.has_volume:
        raise RamanDataUnreadable(
            f"the data file's structure has no cell volume "
            f"({box.unresolvable or 'a box of zero volume'}) -- the "
            f"polarizability needs it")
    return float(box.volume)


#: A MODE BOTH OF WHOSE SIDES HOLD A SPECTRUM -- the view's word for it, a
#: row's ``state`` (`model/datafiles.md` § 9.4).
MODE_FINISHED = "finished"

#: THE WORDS A CALL WITH NO SPECTRUM ENDED IN, as its run's calls say them
#: (`runpoints.state_word`; `execution/runs-of-points.md` § 1.3): a point's
#: ended words (`runpoints.ENDED_WORDS`) but *done*.
_ENDED_SHORT = tuple(w for w in ENDED_WORDS if w != DONE)


def _state_said(states: Mapping[Tuple[Optional[int], int], str],
                key: Tuple[Optional[int], int]) -> str:
    """AN OPTICAL CALL WITH NO SPECTRUM, ITS STATE AS A READER SAYS IT --
    ``key`` its mode and side, the equilibrium ``(None, 0)``; ``states``
    each call's state as its run's calls answer it
    (`siesta.vibration_phases.side_states`; `execution/running-a-job.md`
    § 4.2): ``failed``, ``not run``, ``not done`` or ``left out`` where it
    ended so; else *not ended* (`execution/runs-of-points.md` § 1.3) -- its
    run still going, or no state of it handed.  A view's row and its cuts
    lower say a call's state by it."""
    said = states.get(key)
    return said if said in _ENDED_SHORT else NOT_ENDED


def _reference_frame(optical: Mapping[str, Any]) -> Dict[str, Any]:
    """The data file's frame of the reference geometry -- the equilibrium,
    the one frame of no mode (`model/datafiles.md` § 9.3) -- or ``{}``
    where it lists none yet."""
    return next((f for f in optical.get("frames") or ()
                 if f.get("mode") is None), {})


@dataclass(frozen=True)
class RamanJudged:
    """A RAMAN COLUMN JUDGED by the one relative rule (`activity.channel_cut`)
    at the Raman channel's floor: each mode's share of the strongest real
    mode's strength and its verdict, by its 1-based index, the cut stated
    and the band -- what :func:`judged_raman` answers."""
    relative: Dict[int, Optional[float]]
    active: Dict[int, Optional[bool]]
    cut: Dict[str, Any]
    band: Optional[Dict[str, Any]]


def judged_raman(result, strengths: Mapping[int, Optional[float]],
                 activity_share: Optional[float] = None) -> RamanJudged:
    """THE RAMAN COLUMN ``strengths`` -- each mode's strength at the laser,
    Å⁴/amu, by its 1-based index, ``None`` for one not computed -- JUDGED
    ONCE, by the rule PySCF's stored classes take (`activity.channel_cut`,
    `engines/vibration.md` § 6.6): the strongest taken among the modes
    ``result`` states real (each mode real where ``result`` is ``None``),
    each verdict at ``activity_share`` of it (`activity.read_share`, its
    default when ``None``), the cut stated in the view's words.  Asked by
    the one-result view (:func:`raman_view`) and by the table across the
    stages (`spectra.raman_stages`), so a column's cut stated and the cut
    it was judged by are one."""
    real = ({} if result is None else
            {int(m.index_1based): not m.has_imag for m in result.modes})
    keys = list(strengths)
    values = [strengths[k] for k in keys]
    c = channel_cut(values, [real.get(k, True) for k in keys],
                    present_floor=CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU,
                    activity_share=read_share(activity_share))
    return RamanJudged(
        relative=dict(zip(keys, c.relative(values))),
        active=dict(zip(keys, c.active)),
        cut=c.stated("a4_amu", unit=UNIT_WORDS, active_word=ACTIVE_WORD),
        band=c.band())


def has_optical_route(result) -> bool:
    """Whether ``result``'s Raman is SIESTA's optical route, its calls
    cited -- the only one with a spectrum to take a laser to."""
    return result.raman_route == ROUTE_OPTICAL and bool(result.optical)


def none_computed(result) -> bool:
    """WHETHER THE RUN ASKED FOR ITS RAMAN AND COMPUTED NONE -- its phase
    ended with no route (`engines/vibration-siesta-run.md` § 8): a SIESTA run
    with no mode on, its every optical call left out
    (`engines/vibration-raman.md` § 3), or one planned before every mode was
    whose *Raman for* range kept no mode -- either way no optical call ran.  A
    PySCF sweep still running states no route either, its phase empty."""
    return (result.phase_raman == PHASE_COMPLETE
            and result.raman_route == ROUTE_NONE)


def _way_on_without_a_spectrum(result, run_state: Optional[str]) -> str:
    """WHAT A RESULT WITH NO SPECTRUM TO TAKE A LASER TO OFFERS INSTEAD, from
    its own facts and its run's state, ``run_state``
    (`engines/vibration-raman.md` § 2): a run whose Compute Raman was off,
    that setting; a PySCF result its Raman activities, stored with its modes
    at no laser; a result whose optical calls are not cited, the run again;
    a SIESTA run with no mode on, its every call left out, a weight to raise
    (`engines/vibration-raman.md` § 3); a run whose *Raman for* kept no
    mode, planned before every mode was, that choice; a Raman underway or
    still to come, as the one door answers it (`results.phases_of`), that;
    any other, case 4's words -- the run recorded none."""
    if result.phase_raman == PHASE_NOT_REQUESTED:
        from ..template import setting_label
        return (f"{setting_label('compute_raman')} was off, so the run "
                f"computed no Raman -- turn it on and run the vibration again")
    if result.raman_route == ROUTE_FINITE_DIFFERENCE:
        return ("its Raman activities, computed at no laser, are stored with "
                "its modes (each mode's raman_activity_a4_amu, "
                "engines/vibration-postprocessing.md § 2)")
    if result.raman_route == ROUTE_OPTICAL:
        return "its optical calls are not cited -- run the vibration again"
    if none_computed(result) and result.optical is not None:
        return (f"no mode was on, so no optical calculation ran -- raise a "
                f"weight in the stage's {RAMAN_ORDER_FILE} and launch it "
                f"again")
    if none_computed(result):
        from ..template import setting_label
        modes = setting_label("raman_modes")
        return (f"its {modes} kept no mode, so the run made no optical call "
                f"-- pick modes in {modes} and run the vibration again")
    if phases_of(result, run_state).of("raman").yet:
        return "the run has not computed its Raman yet"
    return "the run recorded no Raman -- its log says why"


def require_optical_route(result, where: str = "", *,
                          run_state: Optional[str]) -> None:
    """Refused unless :func:`has_optical_route` -- saying what the result
    offers instead, ``run_state`` its run's state
    (:func:`_way_on_without_a_spectrum`)."""
    if not has_optical_route(result):
        from ..engine_table import engine
        raise RamanError(
            f"{where}this {engine(result.engine).words} result's Raman is "
            f"not {engine('siesta').words}'s optical route "
            f"({result.raman_route!r}): there is no spectrum to take a "
            f"laser to; {_way_on_without_a_spectrum(result, run_state)}")


def _positive(key: str, value: Any, what: str, *, spell=str) -> float:
    """An asked number -- one finite real number, numpy's among them, by the
    one reading of a number (`units.finite_number`), and positive -- or
    refused by name, a truth value and a text among them: the one rule
    :func:`read_ask` and :func:`raman_view` apply.  ``key`` the value's
    name as an ask sends it, which the refusal carries (its ``key``);
    ``spell`` how its words name it (:func:`read_ask`)."""
    number = finite_number(value)
    if number is None or number <= 0.0:
        raise RamanError(f"{spell(key)} is {what}, a positive number -- not "
                         f"{given_words(value)}", key=key)
    return number


def raman_view(result, optical: Mapping[str, Any], *, laser_nm: float,
               broaden_ev: Optional[float] = None,
               activity_share: Optional[float] = None,
               derived_from: Sequence[Mapping[str, str]] = (),
               cut_ev: Optional[float] = None,
               states: Mapping[Tuple[Optional[int], int], str],
               run_state: Optional[str]) -> RamanView:
    """THE RAMAN OF ``result`` (a `SpectraResults` whose Raman route is
    ``optical``) from its optical calls' data file read back
    (`spectra.optical_data.read_optical_data`): at ``laser_nm``, broadened
    to ``broaden_ev`` -- the run's own width when ``None`` -- each mode's
    verdict at ``activity_share`` of the strongest, read by the one reader
    (`activity.read_share`, its default when ``None``).  ``cut_ev``: the
    same view of the run's spectra CUT THERE -- each frame's stored eps2 kept
    up to it, then spread, integrated and squared as the whole spectrum is:
    what a lower cutoff would have given, read from the run itself
    (`science/vibrational-optical-response.md` § 3.1d;
    `engines/vibration-raman.md` § 3); ``None``, the run's own spectrum, uncut.
    ``states``: each optical call's state as its run's calls answer it, by
    its mode and side (`siesta.vibration_phases.side_states`) -- what a side
    with no spectrum is said by (§ 2 there), every door handing its run's;
    ``{}``, no call's state handed, each such side *not ended*.
    ``run_state`` the run's state (``None``, none handed), by which a
    refusal says *yet* (`results.phases_of`).
    Refused by name: a result whose Raman is not the optical route, a data
    file no optical call has left a spectrum in -- *yet* while its Raman is
    underway or still to come, else its optical call at the equilibrium in
    its state -- whose deck states no width or whose structure no cell, a
    width below the run's, a laser outside the stored spectrum, a share that
    is not one, a cut above the run's own cutoff -- nothing lies there to
    cut."""
    require_optical_route(result, run_state=run_state)
    laser = _positive("laser_nm", laser_nm, "the laser's wavelength in nm")
    share = read_share(activity_share)
    run_ev = run_broaden_ev(optical)
    width = (run_ev if broaden_ev is None else
             _positive("broaden_ev", broaden_ev, "the broadening in eV"))
    omega = photon_energy_ev(laser)
    volume = _cell_volume_a3(optical)
    grid = np.asarray(optical["photon_energy_ev"], dtype=float)
    # NO SPECTRUM: the data file is written with no frame computed before
    # the first optical call ends (`engines/vibration-siesta-run.md` § 8),
    # its photon energies none -- *yet* while its Raman is still coming
    # (`results.phases_of`), else the equilibrium's call in its state.
    if grid.size < 2:
        if phases_of(result, run_state).of("raman").yet:
            raise RamanError("no optical call has finished yet -- the "
                             "spectrum the Raman is derived from is stored "
                             "once the first one does")
        raise RamanError(f"no optical call left a spectrum -- its optical "
                         f"call at the equilibrium is "
                         f"{_state_said(states, (None, 0))}")
    # THE SPECTRA CUT LOWER: the stored grid kept up to the cut, every
    # frame's eps2 with it -- the rest of the view as for the whole spectrum.
    kept = slice(None)
    if cut_ev is not None:
        cut = _positive("cut_ev", cut_ev, "the energy the spectra are cut at, "
                        "in eV")
        top = run_cutoff_ev(optical)
        if cut > top:
            raise RamanError(
                f"a cut at {cut:g} eV is above the run's own cutoff, "
                f"{energy_words(top)} (Optical.Energy.Maximum) -- nothing "
                f"lies there to cut", key="cut_ev")
        kept = slice(0, int(np.searchsorted(grid, cut, side="right")))
        grid = grid[kept]
    spread = spreader(grid, run_ev, width)

    def alphas(frame) -> Optional[Tuple[float, complex]]:
        """A frame's polarizability, static and at the laser -- complex
        there, its imaginary part ``V/4pi eps2(omega)`` -- ``None`` for a
        frame no call computed, its spectrum the fill."""
        if frame is None or frame.get("eps2") is None:
            return None
        y = spread(np.asarray(frame["eps2"])[:, kept].sum(axis=0))
        return (polarizability_a3(volume, eps1_minus_one(grid, y, 0.0)),
                complex(polarizability_a3(volume,
                                          eps1_minus_one(grid, y, omega)),
                        polarizability_a3(volume, eps2_at(grid, y, omega))))

    frames = list(optical.get("frames") or ())
    eq = alphas(_reference_frame(optical) or None)
    rows = []
    for m in result.optical["modes"]:
        sides = {f.get("side"): f for f in frames if f.get("mode") == m["mode"]}
        plus, minus = alphas(sides.get(1)), alphas(sides.get(-1))
        dq = float(m["dq_amu12_ang"])
        if plus is None or minus is None:
            # A SIDE NOT DONE: the row names it and its state as the run's
            # calls answer it -- never a number from one side.
            side_said = {SIDE_WORDS[s]: _state_said(states,
                                                    (int(m["mode"]), s))
                         for s, a in ((1, plus), (-1, minus)) if a is None}
            said = set(side_said.values())
            rows.append((m, None, None,
                         # A SIDE LEFT OUT FIRST: the mode is left out
                         # (`results.modes_computed`), whatever its other.
                         next((w for w in MODE_STATE_ORDER if w in said),
                              NOT_ENDED),
                         "; ".join(f"the {name} side {state}"
                                   for name, state in side_said.items())))
            continue
        d_static = (plus[0] - minus[0]) / (2.0 * dq)
        d_laser = (plus[1] - minus[1]) / (2.0 * dq)
        rows.append((m, d_static, d_laser, MODE_FINISHED, ""))
    # EACH MODE'S VERDICT, by the rule PySCF's stored classes take, on the
    # strengths at the laser -- the cut it took, stated, and each mode's
    # rank against the same strongest real mode, from that one cut
    # (:func:`judged_raman`; the user, 2026-11-22).
    j = judged_raman(result, {int(m["mode"]): None if dl is None
                              else abs(dl) ** 2
                              for m, _s, dl, _st, _w in rows}, share)
    by_index = {int(md.index_1based): md for md in result.modes}
    step = dict(result.optical["step"])
    modes = tuple(RamanMode(
        index_1based=int(m["mode"]), frequency_cm1=float(m["frequency_cm1"]),
        dq_amu12_ang=float(m["dq_amu12_ang"]),
        dalpha_dq_static_a2_per_amu12=ds,
        dalpha_dq_laser_real_a2_per_amu12=None if dl is None else dl.real,
        dalpha_dq_laser_imag_a2_per_amu12=None if dl is None else dl.imag,
        strength_static_a4_amu=None if ds is None else ds * ds,
        strength_laser_a4_amu=None if dl is None else abs(dl) ** 2,
        relative=j.relative[int(m["mode"])], state=st, why=why,
        # HOW FAR ITS FRAMES PUSH ITS MOST-MOVING ATOM -- the outermost
        # move's one formula (`vibration.outermost_move_ang`) at +-dQ.
        largest_move_ang=outermost_move_ang(
            float(m["dq_amu12_ang"]),
            by_index[int(m["mode"])].eigenvector_canonical),
        raman_active=j.active[int(m["mode"])])
        for m, ds, dl, st, why in rows)
    from .infrared import direction_name, direction_words
    direction = tuple(float(x) for x in result.optical["direction"])
    return RamanView(
        laser_nm=laser, photon_energy_ev=omega, broaden_ev=width,
        run_broaden_ev=run_ev, direction=direction,  # type: ignore[arg-type]
        direction_name=direction_name(direction),
        direction_words=direction_words(direction),
        delta_ang=float(result.optical["displacement_ang"]),
        alpha_static_a3=None if eq is None else eq[0],
        alpha_laser_real_a3=None if eq is None else eq[1].real,
        alpha_laser_imag_a3=None if eq is None else eq[1].imag, modes=modes,
        cell_volume_a3=volume,
        spins=tuple(str(s) for s in optical.get("spin") or ()),
        run=str(optical.get("run") or ""), engine=str(result.engine),
        engine_version=str(optical.get("engine_version") or ""),
        derived_from=tuple(dict(d) for d in derived_from),
        step=step, step_words=step_words_of(result, states),
        cut=j.cut, band=j.band,
        degenerate_sets=DegenerateSet.of_rows(result.degenerate_sets),
        spectra_cut_ev=None if cut_ev is None else cut)


#: THE CUTS A RUN'S SPECTRA ARE READ AT, as shares of its own cutoff
#: (`science/vibrational-optical-response.md` § 3.1d, the person's decision
#: 2026-12-09): three, the largest move taken -- one cut landing on a line
#: that moves between the two pushes misleads.
CUT_SHARES = (0.45, 0.50, 0.55)


@dataclass(frozen=True)
class CutEstimate:
    """HOW FAR EACH MODE'S STRENGTH MOVES WHEN THE RUN'S SPECTRA ARE CUT
    LOWER -- an estimate of the size of what its cutoff still leaves out,
    never a bound (`science/vibrational-optical-response.md` § 3.1d) -- or
    why the cuts say nothing (:func:`cut_estimate`)."""
    #: the energies the spectra were cut at, eV (:data:`CUT_SHARES` of the
    #: run's cutoff)
    cuts_ev: Tuple[float, ...]
    #: each computed mode's largest move at the laser over the cuts, relative
    #: to its strength uncut and signed, by its 1-based index; ``None`` for a
    #: mode the move says nothing of -- a side not done, or a leftover
    #: (§ 3.2b there), whose move means nothing.  Empty where :attr:`why`
    #: says why
    moves: Dict[int, Optional[float]]
    #: why the cuts say nothing of the run, in a sentence; ``""`` where they
    #: say something
    why: str
    #: the molecule's Kohn-Sham HOMO-LUMO gap the cuts were read against --
    #: its equilibrium's smallest channel's (the data file's
    #: ``homo_lumo_gap_ev``), eV; ``None`` for a structure that is no
    #: molecule, or a gap not recorded
    gap_ev: Optional[float] = None

    def to_wire(self) -> Dict[str, Any]:
        # EACH NUMBER WITH ITS WORDS, as the page shows it -- the energies
        # as the ``why`` sentence writes them, a move as a signed per cent.
        return {"cuts_ev": list(self.cuts_ev),
                "cuts_words": energy_words(*self.cuts_ev),
                "moves": {str(k): v for k, v in self.moves.items()},
                "moves_words": {str(k): (None if v is None
                                         else f"{100 * v:+.3g} %")
                                for k, v in self.moves.items()},
                "gap_ev": self.gap_ev,
                "gap_words": (energy_words(self.gap_ev)
                              if self.gap_ev is not None else None),
                "why": self.why}


def cut_estimate(result, optical: Mapping[str, Any], view: RamanView, *,
                 active: Optional[Mapping[int, Optional[bool]]] = None,
                 states: Mapping[Tuple[Optional[int], int], str]) -> CutEstimate:
    """THE RUN'S STRENGTHS READ AGAIN WITH ITS SPECTRA CUT LOWER -- at
    :data:`CUT_SHARES` of its own cutoff (:func:`run_cutoff_ev`), each the
    same view cut there (:func:`raman_view`'s ``cut_ev``) at ``view``'s laser
    and width -- each mode's largest relative move, by the science chapter's
    rule (`science/vibrational-optical-response.md` § 3.1d): said only where
    every cut lies above twice the laser's photon energy and, on a molecule
    (`cell.computes_a_molecule`), above its HOMO-LUMO gap at the equilibrium
    (the data file's ``homo_lumo_gap_ev``, its smallest channel's) -- below
    either the pairs a cut drops weigh most, and the move says nothing of
    what the cutoff leaves out; else why, in a sentence.  ``view`` is the
    run's own, uncut: its strengths are what the cuts move from.  A move is
    given for each mode judged Raman-active -- by ``active``, each mode's
    verdict by its 1-based index, where the column shown was judged apart
    from ``view`` (the table across the stages, its merged column's), else
    by ``view``'s own -- a leftover's move meaning nothing (§ 3.2b there).
    ``states`` each optical call's state as its run's calls answer it
    (:func:`raman_view`'s): what an equilibrium with no spectrum is said by."""
    from ..cell import computes_a_molecule
    from ..structure import Structure
    cuts = tuple(share * run_cutoff_ev(optical) for share in CUT_SHARES)
    floor = 2.0 * view.photon_energy_ev
    floor_words = f"twice the laser's photon energy, {energy_words(floor)}"
    gap = None
    if computes_a_molecule(str(result.engine),
                           Structure.from_dict(optical["structure"])):
        equilibrium = _reference_frame(optical)
        if equilibrium.get("eps2") is None:
            return CutEstimate(
                cuts, {}, f"its optical call at the equilibrium is "
                f"{_state_said(states, (None, 0))}, and a molecule's "
                f"cuts are read against the HOMO-LUMO gap it records")
        gaps = [g for g in (equilibrium.get("homo_lumo_gap_ev") or ())
                if g is not None]
        if not gaps:
            return CutEstimate(
                cuts, {}, "its data file records no HOMO-LUMO gap at the "
                "equilibrium, and a molecule's cuts are read against it")
        gap = min(gaps)
        if gap > floor:
            floor = gap
            floor_words = ("the molecule's HOMO-LUMO gap, "
                           + energy_words(floor))
    if cuts[0] <= floor:
        return CutEstimate(
            cuts, {}, f"its lowest cut, {energy_words(cuts[0])} "
            f"({CUT_SHARES[0]:g} of its cutoff), is not above {floor_words}: "
            f"below it the pairs a cut drops weigh most, and the move says "
            f"nothing of what the cutoff leaves out", gap_ev=gap)
    # THE CUT VIEWS OF A VIEW ALREADY MADE: nothing they refuse waits on
    # the run, so no run's state is handed.
    cut_views = [raman_view(result, optical, laser_nm=view.laser_nm,
                            broaden_ev=view.broaden_ev, cut_ev=cut,
                            states=states, run_state=None)
                 for cut in cuts]
    verdicts = (active if active is not None else
                {m.index_1based: m.raman_active for m in view.modes})
    moves: Dict[int, Optional[float]] = {}
    for k, mode in enumerate(view.modes):
        whole = mode.strength_laser_a4_amu
        cut_strengths = [v.modes[k].strength_laser_a4_amu for v in cut_views]
        moves[mode.index_1based] = (
            None if whole is None or not verdicts.get(mode.index_1based)
            or None in cut_strengths
            else max(((s - whole) / whole for s in cut_strengths), key=abs))
    return CutEstimate(cuts, moves, "", gap_ev=gap)


def step_words_of(result, states: Mapping[Tuple[Optional[int], int], str]) -> str:
    """THE RAMAN STEP A RESULT'S OPTICAL CALLS WERE PUSHED BY, in its one
    wording (`vibration.raman_step_words`) -- the view's, and the load's
    before any laser is typed (`web/spectra.md` § 3.3): the rule, ``delta``,
    the fraction, and the modes computed the rule could not take
    (`vibration.modes_the_step_could_not_take`; never a mode left out,
    failed or not run, by ``states``, each optical call's state as its run's
    calls answer it -- `results.modes_computed`)."""
    optical = result.optical
    step = optical["step"]
    return raman_step_words(
        step["rule"], delta_ang=float(optical["displacement_ang"]),
        zero_point_fraction=step["zero_point_fraction"],
        imaginary_modes=modes_the_step_could_not_take(
            optical, result.modes, modes_computed(optical, states)))


def optical_data_of(result_path, result, *,
                    run_state: Optional[str]) -> Path:
    """The optical calls' data file the result at ``result_path`` cites,
    beside it -- refused where the result's Raman is not the optical route,
    ``run_state`` its run's state (:func:`require_optical_route`), or the
    file is not there."""
    path = Path(result_path)
    require_optical_route(result, f"{path.name}: ", run_state=run_state)
    data = path.parent / result.optical["data_file"]
    if not data.is_file():
        raise RamanDataUnreadable(f"{path.name} cites {data.name}, which is "
                                  f"not beside it")
    return data


def raman_view_of(result_path, *, laser_nm: float,
                  broaden_ev: Optional[float] = None,
                  activity_share: Optional[float] = None, result=None,
                  result_bytes: Optional[bytes] = None,
                  optical_bytes: Optional[bytes] = None,
                  cut_ev: Optional[float] = None,
                  states: Mapping[Tuple[Optional[int], int], str],
                  run_state: Optional[str]) -> RamanView:
    """The view of the result at ``result_path`` -- ``<label>.spectra.json``
    or its data file ``<label>.spectra.nc``, read through the result's own
    reader (`sidecars.spectra.read_vibration_result`) -- and the optical
    calls' data file it cites (:func:`optical_data_of`): the data file read
    through its reader, or from ``optical_bytes`` where the caller holds
    them (an export, which copies what it read), and each file named with
    its sha256 -- of the bytes a caller holds, where it holds them; each
    mode's verdict at ``activity_share`` (:func:`raman_view`).  ``result``
    is the result file already read, where the caller holds it, and
    ``result_bytes`` the bytes it was read from (an export, which copies
    them).  ``cut_ev`` the energy the run's spectra are cut at
    (:func:`raman_view`), ``None`` uncut.  ``states`` each optical call's
    state as the run's calls answer it (:func:`raman_view`) -- the caller's,
    from the run's one reading it holds (`siesta.vibration_phases.
    side_states`), never the result's files; ``run_state`` the run's state
    (:func:`raman_view`).  Nothing else is read whole
    into memory (`model/datafiles.md` § 4).  The one door the load door, the
    export, the table across the stages and `postprocess` ask."""
    from ..persist import sha256_of, sha256_of_bytes
    from ..sidecars.spectra import read_vibration_result
    from .optical_data import read_optical_data
    path = Path(result_path)
    if result is None:
        result = read_vibration_result(path)
    data = optical_data_of(path, result, run_state=run_state)
    if optical_bytes is None:
        optical, data_sha = read_optical_data(data), sha256_of(data)
    else:
        optical = read_optical_data(data, data=optical_bytes)
        data_sha = sha256_of_bytes(optical_bytes)
    return raman_view(result, optical,
                      laser_nm=laser_nm, broaden_ev=broaden_ev,
                      activity_share=activity_share, cut_ev=cut_ev,
                      states=states, run_state=run_state,
                      derived_from=({"name": path.name,
                                     "sha256": (sha256_of(path)
                                                if result_bytes is None else
                                                sha256_of_bytes(result_bytes))},
                                    {"name": data.name, "sha256": data_sha}))


def read_ask(raw: Any, *, spell=str) -> Dict[str, Any]:
    """What a page or a script asks of a result's Raman --
    ``{laser_nm, broaden_ev?}`` -- read by the rule :func:`raman_view`
    applies (:func:`_positive`): the laser a positive number of nm, the
    width a positive number of eV or absent (the run's own); any other key,
    or a value of another kind, refused by name (:class:`RamanError`, the
    refusal of one value naming it, its ``key``) -- a value's name as the
    door's caller wrote it (``spell``: the export's ``--laser-nm`` on the
    command line; ``str``, the name itself, by default)."""
    if not isinstance(raw, Mapping):
        raise RamanError(f"raman is an object {{laser_nm, broaden_ev?}}, not "
                         f"{given_words(raw)}")
    from ..persist import unknown_keys
    said = unknown_keys(raw, ASK_KEYS)
    if said:
        raise RamanError(f"raman: {said}")
    if raw.get("laser_nm") is None:
        raise RamanError("raman asks laser_nm: the laser's wavelength in nm",
                         key="laser_nm")
    return {"laser_nm": _positive("laser_nm", raw["laser_nm"],
                                  "the laser's wavelength in nm",
                                  spell=spell),
            "broaden_ev": (None if raw.get("broaden_ev") is None else
                           _positive("broaden_ev", raw["broaden_ev"],
                                     "the broadening in eV", spell=spell))}


# --------------------------------------------------------------------- #
#  The view as a data file -- ``<label>.raman.nc``, an export's          #
# --------------------------------------------------------------------- #

def _mode_numbers():
    """Each mode's numbers -- their variables, the file's own table's."""
    return tuple(v for v in _mode_vars() if v.dtype == "f8")


def _view_vars():
    """The view's own numbers, on the root -- each the view's field its
    variable's key names (`ncdata.key_of`)."""
    from ..ncdata import Var
    from .optical_data import SETTINGS as OPTICAL_SETTINGS
    return (
        Var("laser_nm", (), "given", "nm", "the laser's wavelength",
            "as asked"),
        Var("photon_energy_ev", (), "derived", "eV",
            "the laser's photon energy", "hc / laser_nm: where the "
            "polarizability is read"),
        Var("broaden_ev", (), "given", "eV",
            "the width the spectrum was broadened to",
            "s of SIESTA's Gaussian exp(-(E/s)^2), its full width at half "
            "height 2 sqrt(ln 2) s: the run's own when not asked, never "
            "below it"),
        Var("run_broaden_ev", (), "given", "eV", "the run's own width",
            "the optical deck's Optical.Broaden, the spectrum as SIESTA "
            "computed it"),
        # δ AS THE OPTICAL CALLS' FILE DEFINES IT (`model/datafiles.md`
        # § 9.4: "δ, as the optical calls'") -- one text for both files.
        OPTICAL_SETTINGS["delta_ang"],
        Var("cell_volume_ang3", (), "derived", "angstrom^3",
            "the cell's volume V", "the reference structure's, in "
            "alpha = V/4pi (eps - 1)", key="cell_volume_a3"),
        Var("band_floor_ang4_per_amu", (), "given", "angstrom^4/amu",
            "the Raman channel's band floor",
            "at or below it the strongest mode sets no relative scale: "
            "relative is NaN, and every mode with a strength inactive -- set "
            "on the Placzek activity's scale, which runs above the strength "
            "R",
            key="band_floor_a4_amu"),
        # f AS THE OPTICAL CALLS' FILE DEFINES IT -- one text for both.
        OPTICAL_SETTINGS["zero_point_fraction"],
    )


def _verdict_vars():
    """``/verdict`` -- the cut each mode's verdict was given by, the one
    relative rule's (`activity.channel_cut`), each the view's ``cut`` key."""
    from ..ncdata import Var
    return (
        Var("share", (), "given", "1", "the share",
            "of the strongest strength at the laser the cut is, as asked, "
            f"between 0 and 1 -- {share_words(DEFAULT_ACTIVITY_SHARE)} unless "
            "another was (engines/vibration.md 6.6)",
            key="cut.share"),
        Var("cut_ang4_per_amu", (), "derived", "angstrom^4/amu", "the cut",
            "a mode whose strength at the laser lies above it is "
            "Raman-active: the share times the strongest, under no band the "
            "band floor; NaN with no real mode's strength",
            key="cut.cut_a4_amu"),
        Var("strongest_ang4_per_amu", (), "derived", "angstrom^4/amu",
            "the strongest strength",
            "the strongest strength at the laser among the modes whose "
            "frequency is real -- the one the cut is a share of; NaN with "
            "no real mode's strength",
            key="cut.strongest_a4_amu"),
        Var("widest_gap_decades", (), "derived", "1", "the widest gap",
            "between neighbouring strengths at the laser on a log scale, in "
            "decades -- stated beside the verdict, never deciding it; NaN "
            "with fewer than two strengths above zero, no band, or no real "
            "mode's strength",
            key="cut.widest_gap_decades"),
        Var("above_gap_ang4_per_amu", (), "derived", "angstrom^4/amu",
            "the strength above the widest gap", "NaN alike",
            key="cut.above_gap_a4_amu"),
        Var("below_gap_ang4_per_amu", (), "derived", "angstrom^4/amu",
            "the strength below the widest gap", "NaN alike",
            key="cut.below_gap_a4_amu"),
    )


def _equilibrium_vars():
    """Frame 0's polarizability -- the view's fields, each its variable's key."""
    from ..ncdata import Var
    return (
        Var("alpha_static_ang3", (), "derived", "angstrom^3",
            "the polarizability, static", "V/4pi (eps1 - 1) at zero "
            "frequency, light along the direction; eps1 by Kramers-Kronig "
            "over the stored spectrum, cut at its highest energy", key="alpha_static_a3"),
        Var("alpha_laser_real_ang3", (), "derived", "angstrom^3",
            "the polarizability at the laser, its real part",
            "V/4pi (eps1 - 1) at the laser's frequency; eps1 by "
            "Kramers-Kronig over the stored spectrum, cut at its highest "
            "energy", key="alpha_laser_real_a3"),
        Var("alpha_laser_imag_ang3", (), "derived", "angstrom^3",
            "the polarizability at the laser, its imaginary part",
            "V/4pi eps2 at the laser's frequency -- zero off any electronic "
            "transition", key="alpha_laser_imag_a3"),
    )


def _mode_vars():
    from ..ncdata import Var, coordinate
    from .optical_data import DQ_DEFINITION
    return (
        coordinate("mode"),
        Var("frequency_cm1", ("mode",), "given", "cm-1",
            "the mode's frequency", "the harmonic frequency"),
        Var("dq_amu12_ang", ("mode",), "given", "amu^1/2 angstrom",
            "the displacement along the mode", DQ_DEFINITION),
        Var("dalpha_dq_static_ang2_per_amu12", ("mode",), "derived",
            "angstrom^2/amu^1/2", "the polarizability's change, static",
            "[alpha(+dQ) - alpha(-dQ)] / 2dQ at zero frequency", key="dalpha_dq_static_a2_per_amu12"),
        Var("dalpha_dq_laser_real_ang2_per_amu12", ("mode",), "derived",
            "angstrom^2/amu^1/2",
            "the polarizability's change at the laser, its real part",
            "[alpha1(+dQ) - alpha1(-dQ)] / 2dQ at the laser's frequency, "
            "alpha1 = V/4pi (eps1 - 1)", key="dalpha_dq_laser_real_a2_per_amu12"),
        Var("dalpha_dq_laser_imag_ang2_per_amu12", ("mode",), "derived",
            "angstrom^2/amu^1/2",
            "the polarizability's change at the laser, its imaginary part",
            "[alpha2(+dQ) - alpha2(-dQ)] / 2dQ at the laser's frequency, "
            "alpha2 = V/4pi eps2 -- zero off any electronic transition", key="dalpha_dq_laser_imag_a2_per_amu12"),
        Var("strength_static_ang4_per_amu", ("mode",), "derived",
            "angstrom^4/amu", "the Raman strength, static",
            "R = (dalpha/dQ)^2 at zero frequency, light along the direction", key="strength_static_a4_amu"),
        Var("strength_laser_ang4_per_amu", ("mode",), "derived",
            "angstrom^4/amu", "the Raman strength at the laser",
            "R = |dalpha/dQ|^2 = real^2 + imag^2 at the laser's frequency, "
            "light along the direction", key="strength_laser_a4_amu"),
        Var("relative", ("mode",), "derived", "1",
            "the strength over the strongest mode's",
            "at the laser, over the strongest such strength among the modes "
            "whose frequency is real, not imaginary; NaN for every mode when "
            "that strongest is at or below band_floor_ang4_per_amu, or with "
            "no real mode's strength"),
        Var("largest_move_ang", ("mode",), "derived", "angstrom",
            "how far its frames push its most-moving atom",
            "dQ max_k |L_k|: delta for every mode under force_constant_step"),
        Var("raman_active", ("mode",), "derived", "1",
            "whether Raman-active",
            "the verdict on the strength at the laser by the one relative "
            "rule (engines/vibration.md 6.6), the cut in /verdict; -1 for a "
            "mode with a side not done, and for every mode with no real "
            "mode's strength to judge by", dtype="i1", flag=True),
        # THE STATES IN THEIR OWN WORDS -- the view's finished
        # (:data:`MODE_FINISHED`), a point's (`runpoints`).
        Var("state", ("mode",), "state", "", "the mode's state",
            f"{MODE_FINISHED}; or, a side not done, that side's state -- "
            f"{', '.join(_ENDED_SHORT)} or {NOT_ENDED} -- its numbers then "
            f"the fill", dtype=str),
        Var("why", ("mode",), "state", "", "why a value is missing",
            "the side not done and its state; empty when finished",
            dtype=str),
    )


def raman_data_bytes(view: RamanView, *, label: str) -> Tuple[str, bytes]:
    """``(name, bytes)`` -- ``<label>.raman.nc``, the view through the
    data-file framework (`model/datafiles.md`): ``/`` what it is and what it
    was derived from (§ 2b), the laser, the widths, ``delta``, the cell's
    volume and the band floor, the direction and the spin channels summed,
    the run and SIESTA's version; ``/equilibrium`` frame 0's alpha;
    ``/modes`` each mode's numbers."""
    from .. import __version__
    from ..ncdata import (NC_LOCK, as_bytes, copy_stated, empty, in_memory,
                          json_attrs, state, write_group)
    name = f"{label}{RAMAN_FILE}"
    numbers = {**view.__dict__,
               "band_floor_a4_amu": CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU}
    # THE STEP'S RULE AND ITS WORDS, texts the file states as attributes
    # beside their numbers -- the rule as the optical calls' file states it
    # (`optical_data.step_attrs`).
    from .optical_data import step_attrs
    texts = {**step_attrs(view.step), "step_words": view.step_words}
    with NC_LOCK:
        ds = in_memory(name)
        state(ds, title=WHAT, schema=RAMAN_SCHEMA,
              molbuilder_version=__version__,
              derived_from=", ".join(d["name"] for d in view.derived_from),
              engine=view.engine, engine_version=view.engine_version,
              computed_in=view.run)
        ds.setncatts(json_attrs({
            "label": label,
            "direction": list(view.direction),
            "spins": list(view.spins),
            "run": view.run,
            "derived_from": [dict(d) for d in view.derived_from],
            **texts},
            RECORD_ATTRS))
        for g, vars_, title in (
                (ds, _view_vars(), None),
                (ds.createGroup("equilibrium"), _equilibrium_vars(),
                 "frame 0's polarizability, the force-constant run's "
                 "reference geometry: static, and at the laser its real and "
                 "imaginary parts")):
            values = {v.name: empty(v, {}) for v in vars_}
            copy_stated(numbers, vars_, (), values)
            write_group(g, {}, vars_, values, title=title)
        g = ds.createGroup("verdict")
        # THE CUT'S WORDS, and the band the strengths hold with the rule's
        # word for it -- the view's `band`, none where no strength was
        # computed yet.
        g.setncatts({"words": str(view.cut["words"]),
                     **({} if view.band is None else {
                         "found": str(view.band["found"]),
                         "holds_a_band": int(view.band["holds_a_band"])})})
        vars_ = _verdict_vars()
        values = {v.name: empty(v, {}) for v in vars_}
        copy_stated(numbers, vars_, (), values)
        write_group(g, {}, vars_, values,
                    title="the cut each mode's verdict was given by, and "
                          "the sentence that says it, words; whether the "
                          "strengths hold a band, holds_a_band, and what the "
                          "widest gap among them is, found -- "
                          f"{', '.join(FOUND_WORDS[:-1])} or "
                          f"{FOUND_WORDS[-1]} -- neither where no strength "
                          "was computed")
        g = ds.createGroup("modes")
        vars_ = _mode_vars()
        sizes = {"mode": len(view.modes)}
        values = {v.name: empty(v, sizes) for v in vars_}
        # EACH MODE'S ROW, its fields at their keys: every variable but the
        # mode's own axis.
        stated = tuple(v for v in vars_ if v.kind != "coordinate")
        for k, m in enumerate(view.modes):
            values["mode"][k] = m.index_1based
            copy_stated(vars(m), stated, (k,), values)
        write_group(g, sizes, vars_, values,
                    title="each mode's change of the polarizability "
                          "and its Raman strength, at the laser and static")
        data = as_bytes(ds)
    return name, data


def read_raman_data(path) -> Dict[str, Any]:
    """``<label>.raman.nc`` back as data -- its attributes, its numbers,
    frame 0's alpha and each mode's row, keyed as the view keys its modes
    (``index_1based``, :class:`RamanMode`); read by key (:data:`FAMILY`:
    another schema refused by name, one below its floor with the way back,
    the view exported again) -- read whole (`ncdata.read_file`), each value
    as the file states it or as its family's row supplies it."""
    from ..ncdata import key_of, put_at_key, read_file, unflag, unnumber_attr
    from .optical_data import step_of
    got = read_file(path, family=FAMILY, error=RamanDataUnreadable,
                    records=RECORD_ATTRS, whole=False)
    attrs, groups = got["attrs"], got["groups"]
    out: Dict[str, Any] = {
        "label": str(attrs.get("label", "")),
        **{k: attrs[k] for k in RECORD_ATTRS},
        **{k: str(attrs.get(k, "")) for k in (
            "run", "engine_version", "molbuilder_version", "step_words")}}
    for at, vars_ in (("", _view_vars()),
                      ("equilibrium", _equilibrium_vars()),
                      ("verdict", _verdict_vars())):
        held = groups[at]["variables"]
        for v in vars_:
            put_at_key(out, v, unnumber_attr(held[v.name]["data"]))
    va = groups["verdict"]["attrs"]
    out["cut"]["words"] = str(va["words"])
    out["band"] = ({"holds_a_band": bool(int(va["holds_a_band"])),
                    "found": str(va["found"])} if "found" in va else None)
    out["step"] = step_of(attrs, out["step"]["zero_point_fraction"])
    mv = groups["modes"]["variables"]
    rows: List[Dict[str, Any]] = []
    for k in range(int(mv["mode"]["data"].shape[0])):
        rows.append({
            "index_1based": int(mv["mode"]["data"][k]),
            **{key_of(v): unnumber_attr(mv[v.name]["data"][k])
               for v in _mode_numbers()},
            "raman_active": unflag(mv["raman_active"]["data"][k]),
            "state": str(mv["state"]["data"][k]),
            "why": str(mv["why"]["data"][k])})
    out["modes"] = rows
    return out


__all__ = ["ASK_KEYS", "FAMILY", "RAMAN_SCHEMA", "RamanError",
           "RAMAN_FILE", "RamanMode", "RamanView", "WHAT",
           "width_words", "RamanJudged", "judged_raman",
           "eps1_minus_one", "eps2_at", "has_optical_route",
           "optical_data_of", "spreader",
           "photon_energy_ev", "polarizability_a3", "raman_data_bytes",
           "require_optical_route",
           "raman_view", "raman_view_of", "read_ask", "read_raman_data",
           "run_broaden_ev", "run_cutoff_ev", "step_words_of",
           "CUT_SHARES", "CutEstimate", "cut_estimate"]
