"""Which modes a per-mode step runs on -- PySCF's orbital probe, SIESTA's
optical calls -- and which modes a motion moves, a mode selection's window
(`vibration.ModeSelection.window`).

One function chooses, :func:`select_modes`; one says which numbers of an
explicit list name a run's modes, :func:`listed_modes` -- the one answer
the run's selector, the PySCF script's word on the numbers it drops,
prep's count and the Methods paragraph ask; and one
says a window in words, :func:`frequency_range_words` -- the wording every
place that states a window uses: a mode selection's steps, the Methods
paragraph and the PySCF deck; and the order a
SIESTA vibration's optical calls run in, :func:`read_order` (a stage's
``raman-order``) and :func:`next_optical` (the rule;
``engines/vibration.md`` § 5.12).  The jobs import them: this
file travels beside the job inside ``mb_pyscf.pyz``, ``mb_vibration.pyz``
and ``mb_monitor.pyz`` (``engines/pyscf.md`` § 3, ``engines/vibration.md``
§ 5.11), where molbuilder is not installed -- so it imports one module of
molbuilder's, the units table (`units`, a wavenumber's spelling on a page),
two ways, and declares it (:data:`TRAVELS_WITH`).

The selectors (`engines/vibration.md` § 3.1, § 4.8):

    skip      -> []  (the probe's: none)
    all       -> every mode inside the frequency window, when one is given
    range     -> every mode inside the frequency window (Raman for's)
    explicit  -> exactly the listed modes (the probe's); the window is
                 IGNORED -- the person named specific modes, and the
                 window does not override that
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

# TWO WAYS, because this module travels beside the job (see the header).
try:                                        # inside molbuilder
    from ..units import UNIT_ON_A_PAGE
except ImportError:                         # beside a job, in a bundle
    from units import UNIT_ON_A_PAGE  # type: ignore[no-redef]

#: A WAVENUMBER'S UNIT AS A SENTENCE WRITES IT -- the units table's.
_WAVENUMBER_UNIT = UNIT_ON_A_PAGE["cm-1"]


def select_modes(frequencies_cm1: Sequence[float], selection: str, *,
                 explicit: Sequence[int] = (),
                 freq_min_cm1: Optional[float] = None,
                 freq_max_cm1: Optional[float] = None) -> List[int]:
    """The 1-based numbers of the modes a per-mode step runs on.

    ``frequencies_cm1`` holds every mode's frequency in its order, so mode
    ``n`` is ``frequencies_cm1[n - 1]``; an imaginary mode's is negative.
    ``explicit`` is the listed modes as the config's one reader gives them
    (`PySCFConfig.explicit_modes`: sorted, each once).  The window
    ``[freq_min_cm1, freq_max_cm1]`` is closed, and either bound ``None``
    leaves that side open -- a negative minimum opts imaginary modes in.

    A listed number that names no mode is dropped (:func:`listed_modes`):
    nothing can be probed for it, and the selection is what the run
    records.  Prep names such numbers from the count it states before the
    run (R2's), and the script says which it dropped.
    """
    if selection == "skip":
        return []
    if selection == "explicit":
        return listed_modes(explicit, len(frequencies_cm1))[0]
    if selection in ("all", "range"):
        return [n for n, f in enumerate(frequencies_cm1, start=1)
                if (freq_min_cm1 is None or f >= freq_min_cm1)
                and (freq_max_cm1 is None or f <= freq_max_cm1)]
    raise ValueError(f"mode selection {selection!r}: the selectors are "
                     f"'skip', 'all', 'range' and 'explicit'")


def listed_modes(explicit: Sequence[int],
                 n_modes: int) -> Tuple[List[int], List[int]]:
    """THE MODES AN EXPLICIT LIST NAMES, of a run reporting ``n_modes``
    (`engines/vibration.md` § 4.8): ``(named, unnamed)`` -- the listed
    numbers that name one of its modes, 1 … ``n_modes``, and those that name
    none, each in the list's order.  The one answer the run asks -- its
    selector (:func:`select_modes`, its ``explicit`` arm) and the PySCF
    script's word on the numbers it drops -- and prep's count and the
    Methods paragraph ask of the count R2 states before the run
    (`validation.spectra.modes_of`), so all of them count one set."""
    n = int(n_modes)
    return ([k for k in explicit if 1 <= k <= n],
            [k for k in explicit if not 1 <= k <= n])


def frequency_range_words(freq_min_cm1, freq_max_cm1) -> str:
    """A frequency window in words, either end blank for none -- *from 1000
    to 2000 cm⁻¹*, *from 1000 cm⁻¹ up*, *up to 2000 cm⁻¹* -- or ``""`` for
    no window, which each caller says in its own words.  The one wording of
    the window :func:`select_modes` takes: a mode selection's window step
    (`vibration.ModeSelection.window`), the Methods paragraph and *Raman
    for*'s range in the PySCF deck."""
    if freq_min_cm1 is None and freq_max_cm1 is None:
        return ""
    if freq_max_cm1 is None:
        return f"from {float(freq_min_cm1):g} {_WAVENUMBER_UNIT} up"
    if freq_min_cm1 is None:
        return f"up to {float(freq_max_cm1):g} {_WAVENUMBER_UNIT}"
    return (f"from {float(freq_min_cm1):g} to {float(freq_max_cm1):g} "
            f"{_WAVENUMBER_UNIT}")


def read_order(text: str) -> Tuple[Dict[int, float], List[str]]:
    """THE WEIGHTS a stage's ``raman-order`` gives (`engines/vibration.md`
    § 5.12, item 4): each line a mode and a weight, ``#`` beginning a
    comment -- the mode a whole number, 0 the equilibrium, the weight any
    finite number; a mode listed twice takes its last line.  ``skipped``
    holds every line that is neither blank nor those two numbers, for the
    caller to say: a line read wrong never stops a run."""
    weights: Dict[int, float] = {}
    skipped: List[str] = []
    for line in text.splitlines():
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        try:
            if len(words) != 2:
                raise ValueError
            mode, weight = int(words[0]), float(words[1])
            if mode < 0 or not math.isfinite(weight):
                raise ValueError
        except ValueError:
            skipped.append(line.strip())
            continue
        weights[mode] = weight
    return weights, skipped


def call_weight(mode: Optional[int], weights: Mapping[int, float]) -> float:
    """THE WEIGHT AN OPTICAL CALL OF ``mode`` HAS (`engines/vibration.md`
    § 5.12, item 4): its mode's in ``weights`` -- the equilibrium (``None``)
    counting as mode 0 -- and 0 for a mode not listed.  What the pick ranks
    by (:func:`next_optical`) and what the run's index records beside it."""
    return float(weights.get(0 if mode is None else int(mode), 0.0))


def next_optical(points: Sequence[Tuple[str, Optional[int]]],
                 weights: Mapping[int, float]) -> Optional[str]:
    """THE CALL TO RUN NEXT (`engines/vibration.md` § 5.12, item 4): among
    ``points`` -- the optical calls still to run, each its folder's name and
    its mode (``None`` the equilibrium, mode 0), in the run's listing order
    -- the one whose mode weighs most, a mode not listed weighing 0; equal
    weights by mode number, the equilibrium first, then the listing order,
    so a mode's two calls run one after the other and, every weight 0, the
    order is the listing's.  ``None`` when none is left."""
    if not points:
        return None

    def rank(item):
        k, (_name, mode) = item
        return (-call_weight(mode, weights),
                0 if mode is None else int(mode), k)

    return min(enumerate(points), key=rank)[1][0]


__all__ = ["call_weight", "frequency_range_words", "listed_modes",
           "next_optical",
           "read_order", "select_modes"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.units",)

#: ITS NAME BESIDE A JOB (`runwrap.bundle_members`): the name the PySCF
#: script has always imported it by -- a rename would change the script's
#: text and refuse a launched stage's prep as another calculation.
TRAVELS_AS = "mode_selection"
