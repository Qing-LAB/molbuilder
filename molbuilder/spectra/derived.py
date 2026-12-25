"""A mode's DERIVED values -- one derivation, for every writer of a result
file and for the reader's check (`engines/vibration.md` § 6.6,
`engines/vibration-record.md` § 3, I16).

MODULE  spectra.derived (L2 by the index, `architecture.md`; it imports
        the activity classes, the oscillator's mechanics (`oscillator`), a
        mode's numbers (`vibration`), and from `spectra.normal_modes` the
        modes' temperatures, the one harmonic path on a stored block with
        its wavenumbers both ways (`modes_of_block`, `frequencies_cm1`,
        `eigenvalues_of`) and the degenerate sets' rule and table
        (`degenerate_sets`, `degenerate_set_rows`), numpy -- nothing that
        needs the package installed; the force constants' key from
        `spectra.result_keys`, asked where it is read, as that module asks
        this one as it loads)
ROLE    from what a mode STATES -- its frequency, its canonical eigenvector
        and its two strengths -- and the masses the modes were weighted by,
        the values a result states derived from them: whether it is
        imaginary (its frequency's sign, `vibration.is_imaginary`, the one
        rule every derivation here reads it by), the activity classes (`spectra.activity`, a decision against the
        whole run), the zero-point amplitude and every free atom's
        displacement at it, each free atom's share of the motion, the
        largest zero-point move, the reduced mass and force constant, and
        the block of each mode's spread and mean quanta at the modes' own
        temperatures, and a probed mode's nodes, weights, average, shift and
        marks (`vibration.probe_derivations`, `engines/vibration-record.md`
        § 4) -- each by its one home (`oscillator`, `vibration`), composed
        there; this module states them -- and, where a result stores its force
        constants, the modes themselves checked against them by the one
        harmonic path (:func:`modes_disagreements`, § 6.6); the degenerate sets
        its modes make (:func:`sets_of`), and those a result states checked
        against them (:func:`sets_disagreements`, § 4.5, § 6.6)
USED-BY the one writer of a result file, every engine's
        (`sidecars.spectra.write_spectra_payload`); `SpectraResults.to_dict`;
        the reader's check (`SpectraResults.from_dict`) -- the derived values,
        the modes against the force constants and the degenerate sets
        against the structure (:func:`sets_disagreements`); the result's
        reading of a file that states no sets (`results.FAMILY`,
        :func:`sets_of`); the classes at
        the share a person asks (:func:`activity_classes`) -- the load
        door's and a script's (`postprocess.activity_classes`) -- and the
        load door's band of each stored channel (`web.blueprints.spectra`,
        :func:`channel_bands`); the result's keys (`spectra.result_keys`:
        :data:`DERIVED_MODE_KEYS`, :data:`THERMAL_KEY`) and its data file
        (`spectra.datafile`: :data:`THERMAL_KEY`); the one rule of two
        frequencies (:func:`eigenvalues_agree`), which a frame set read back
        at other masses asks too (`vibration_frames`)
TRAVELS in both bundles -- the PySCF script's and a SIESTA vibration's
        (`runwrap.members`) -- so it imports its siblings two ways and
        nothing else of molbuilder

**Written beside what they come from, and checked on read** (user,
2026-10-10: "explicit is always better than implicit in data science"): a
result file states every derived value, so a person reads it without
molbuilder, and a reader computes each again with this module and refuses a
file whose stored value disagrees -- a file never carries a number its own
inputs contradict.  The activity class is a decision, so its rule
(`spectra.activity`) is part of the file's definition: changing it is a new
schema version.  The modes' temperatures are a choice too, and the file's
own: the writer states them, the reader checks each row at the temperatures
the file states and never rebuilds the list (§ 6.6), so a later list -- the
thermochemistry's grid is a display choice -- changes new files only; and
the check's tolerance stands above what a constant's last digits move, so a
later correction of the constants changes new files only too (§ 6.7).
"""
from __future__ import annotations

import math
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

# TWO WAYS, because this module travels beside the job (see the header).
try:                                        # inside molbuilder
    from ..oscillator import zero_point_amplitude_amu12_ang
    from ..vibration import (PROBE_DERIVED_KEYS, THERMAL_ROW_KEYS,
                             force_constant_mdyn_per_ang, is_imaginary,
                             largest_zero_point_move_ang, motion_shares_of,
                             probe_derivations, reduced_mass_amu,
                             thermal_row, zero_point_displacement_ang)
    from .activity import channel_cuts, classify_modes
    from .normal_modes import (degenerate_set_rows, degenerate_sets,
                               eigenvalues_of, frequencies_cm1,
                               mode_temperatures, modes_of_block)
except ImportError:                         # beside a job, in a bundle
    from oscillator import (  # type: ignore[no-redef]
        zero_point_amplitude_amu12_ang)
    from vibration import (  # type: ignore[no-redef]
        PROBE_DERIVED_KEYS, THERMAL_ROW_KEYS, force_constant_mdyn_per_ang,
        is_imaginary, largest_zero_point_move_ang, motion_shares_of,
        probe_derivations, reduced_mass_amu, thermal_row,
        zero_point_displacement_ang)
    from activity import (  # type: ignore[no-redef]
        channel_cuts, classify_modes)
    from normal_modes import (  # type: ignore[no-redef]
        degenerate_set_rows, degenerate_sets, eigenvalues_of,
        frequencies_cm1, mode_temperatures, modes_of_block)

#: THE KEYS A MODE'S ROW CARRIES THAT ARE DERIVED from its other keys
#: (`engines/vibration.md` § 6.3): what every writer states and the reader
#: checks -- whether the mode is imaginary its frequency's sign
#: (`vibration.is_imaginary`), the one rule every other derivation here reads
#: it by.
DERIVED_MODE_KEYS = ("has_imag", "ir_active", "raman_active",
                     "activity_class", "zero_point_amplitude_amu12_ang",
                     "zero_point_displacement_ang",
                     "motion_share", "largest_zero_point_move_ang",
                     "reduced_mass_amu", "force_constant_mdyn_per_ang")

#: THE RESULT'S BLOCK OF EACH MODE'S SPREAD AND MEAN QUANTA
#: (`engines/vibration.md` § 6.2), its keys a mode's thermal row's
#: (`vibration.THERMAL_ROW_KEYS`: ``temperature_k``,
#: ``thermal_spread_amu12_ang``, ``mean_quanta``).
THERMAL_KEY = "modes_thermal"

#: How far a stored derived number may be from its derivation, relative
#: (`engines/vibration.md` § 6.7): far below any physical meaning, so a hand
#: edit, a wrong formula or a wrong unit is caught; far above what a
#: constant's last digits move -- a mode's mean quanta in the cold moves by
#: ``x = h c nu / k_B T`` times a constant's relative change, ``x`` up to
#: 745 -- or another machine's rounding, so a later correction of the
#: constants changes new files only.
DERIVED_RTOL = 1e-6
#: ...and the distance under which two numbers are the same whatever their
#: ratio: the smallest normal double.  Below it a number's last bit is no
#: longer a small part of it, and ``exp`` is not rounded alike on every
#: machine -- the job's node writes a mode's mean quanta in the cold, the
#: server reads it (§ 6.7).  No physical derived value comes near it.
DERIVED_FLOOR = sys.float_info.min


def eigenvalues_agree(a: float, b: float, largest: float) -> bool:
    """THE ONE RULE OF TWO FREQUENCIES (`engines/vibration.md` § 6.6):
    two eigenvalues of the mass-weighted Hessian, ``sign(nu) (nu / c)^2``
    (`normal_modes.eigenvalues_of`), the same where ``|a - b| <= r
    Lambda`` -- ``r`` :data:`DERIVED_RTOL`, ``Lambda`` the largest
    eigenvalue's size among the modes (``largest``, floored at
    :data:`DERIVED_FLOOR`): rounding moves every eigenvalue of a symmetric
    matrix by the same amount at most, a soft mode's frequency the most in
    relative terms.  Asked by the check on read (:func:`modes_disagreements`)
    and by a frame set read back at other masses, its mode's frequency the
    mode's own where the two agree (`vibration_frames`, `engines/vibration-
    frames.md` § 5)."""
    return abs(float(a) - float(b)) <= DERIVED_RTOL * max(float(largest),
                                                          DERIVED_FLOOR)


def _channels_of(modes: Sequence[Mapping[str, Any]]):
    """``(ir, raman, real)`` -- what the mode rows state of their channels:
    the strengths ``ir_intensity_km_mol`` and ``raman_activity_a4_amu``, and
    whether each frequency is real, by its sign (`vibration.is_imaginary`),
    an imaginary mode never the reference."""
    return ([m.get("ir_intensity_km_mol") for m in modes],
            [m.get("raman_activity_a4_amu") for m in modes],
            [not is_imaginary(m["frequency_cm1"]) for m in modes])


def activity_classes(modes: Sequence[Mapping[str, Any]], *,
                     activity_share: Optional[float] = None
                     ) -> List[Dict[str, Any]]:
    """Each mode's activity classes from what its row states
    (:func:`_channels_of`), by the one rule at ``activity_share``
    (`spectra.activity.classify_modes`, `engines/vibration.md` § 6.6): the
    writers' and the reader's at the default
    (``None``, `activity.DEFAULT_ACTIVITY_SHARE`); the load door's at the
    share a person asks.  ``modes`` are mode rows, each a mapping stating
    its frequency and strengths, as a result file states them -- anything
    else refused by name."""
    rows = list(modes)
    # A ROW THAT STATES NO FREQUENCY is refused in the same words, the rows
    # named: its frequency's sign says whether the mode is real.
    unstated = [k for k, m in enumerate(rows, start=1)
                if isinstance(m, Mapping) and "frequency_cm1" not in m]
    if unstated or not all(isinstance(m, Mapping) for m in rows):
        raise TypeError(
            "activity_classes takes a result's mode rows, each a mapping as "
            "the file states it (frequency_cm1, ir_intensity_km_mol, "
            "raman_activity_a4_amu) -- "
            + (f"row{'s' if len(unstated) > 1 else ''} "
               f"{', '.join(str(k) for k in unstated)} of those given "
               f"state{'' if len(unstated) > 1 else 's'} no frequency_cm1"
               if unstated else
               "a vibration's Mode states no strength: its views are "
               "infrared_view and raman_view"))
    return classify_modes(*_channels_of(rows),
                          activity_share=activity_share)


def channel_bands(modes: Sequence[Mapping[str, Any]]
                  ) -> Dict[str, Optional[Dict[str, Any]]]:
    """``{"ir": ..., "raman": ...}`` -- whether each channel the mode rows
    state holds a band, and the rule's word for what it found
    (`spectra.activity.channel_cuts`, `ChannelCut.band`), ``None`` for a
    channel no mode states: the load door's answer for a chart lane that
    draws the file's own values.  The band and the widest gap's name are
    no share's (§ 6.6), so the cuts are asked at the default."""
    return {key: c.band()
            for key, c in channel_cuts(*_channels_of(modes)).items()}


def mode_derivations(modes: Sequence[Mapping[str, Any]],
                     masses_free_amu: Optional[Sequence[float]]
                     ) -> List[Dict[str, Any]]:
    """Each mode's derived values, ``{key: value}`` over
    :data:`DERIVED_MODE_KEYS`, from the mode rows as a result file states
    them (``frequency_cm1``, ``eigenvector_canonical``,
    ``ir_intensity_km_mol``, ``raman_activity_a4_amu``) and the free atoms'
    masses in the free list's order (``None`` before any geometry exists:
    no shares), in mode order."""
    if not modes:
        return []
    # THE STORED CLASSES ARE THE DEFAULT SHARE'S (§ 6.6): a file means the
    # same whoever reads it, whatever share is asked when reading.
    flags = activity_classes(modes)
    out: List[Dict[str, Any]] = []
    for m, flag in zip(modes, flags):
        frequency = m["frequency_cm1"]
        imaginary = is_imaginary(frequency)
        q = zero_point_amplitude_amu12_ang(frequency, imaginary)
        rows = m.get("eigenvector_canonical")
        mu = None if rows is None else reduced_mass_amu(rows)
        moves = (None if rows is None else
                 zero_point_displacement_ang(frequency, imaginary, rows))
        out.append({
            "has_imag": imaginary,
            **flag,
            "zero_point_amplitude_amu12_ang": q,
            "zero_point_displacement_ang": (
                None if moves is None else moves.tolist()),
            "motion_share": (
                None if rows is None or masses_free_amu is None else
                motion_shares_of(rows, masses_free_amu).tolist()),
            "largest_zero_point_move_ang": (
                None if rows is None else
                largest_zero_point_move_ang(frequency, imaginary, rows)),
            "reduced_mass_amu": mu,
            "force_constant_mdyn_per_ang": force_constant_mdyn_per_ang(
                frequency, mu),
        })
    return out


def thermal_block(modes: Sequence[Mapping[str, Any]],
                  temperatures_k: Sequence[float]
                  ) -> Optional[Dict[str, Any]]:
    """The result's ``modes_thermal`` (`engines/vibration.md` § 6.2): the
    temperatures ``temperatures_k`` and each mode's spread and mean quanta
    at each, in mode order -- an imaginary mode's ``None``; ``None`` where
    the result has no modes yet, stated so from the run's first write
    (§ 6.5)."""
    if not modes:
        return None
    temps = [float(t) for t in temperatures_k]
    rows = [thermal_row(m["frequency_cm1"], is_imaginary(m["frequency_cm1"]),
                        temps)
            for m in modes]
    return dict(zip(THERMAL_ROW_KEYS,
                    (temps, [spreads for spreads, _ in rows],
                     [quanta for _, quanta in rows])))


def stated_temperatures(block: Any) -> Optional[Any]:
    """The modes' temperatures a result's ``modes_thermal`` states -- its
    ``temperature_k`` as written, ``None`` where it states none (no block,
    or a block without them) -- for the writer and the reader alike.  A
    block that is not one, or states a key outside
    :data:`THERMAL_ROW_KEYS`, is refused by name: the reader's rule
    (`engines/vibration.md` § 6.7), a file states its block whole."""
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise ValueError(f"{THERMAL_KEY} is a block of "
                         f"{list(THERMAL_ROW_KEYS)}; got {block!r}")
    unknown = sorted(set(block) - set(THERMAL_ROW_KEYS))
    if unknown:
        raise ValueError(f"{THERMAL_KEY} states {unknown}, none of its keys "
                         f"{list(THERMAL_ROW_KEYS)}")
    return block.get(THERMAL_ROW_KEYS[0])


def with_derived(modes: Sequence[Mapping[str, Any]],
                 masses_free_amu: Optional[Sequence[float]]
                 ) -> List[Dict[str, Any]]:
    """The mode rows, each with its derived values stated beside the rest
    -- a probed mode's block with its own (:func:`probe_derivations`) --
    what a writer writes; ``masses_free_amu`` as :func:`mode_derivations`
    takes them."""
    out = []
    for m, d in zip(modes, mode_derivations(modes, masses_free_amu)):
        row = {**dict(m), **d}
        block = row.get("electronic_structure")
        if block is not None:
            row["electronic_structure"] = {
                **dict(block),
                **probe_derivations(row["frequency_cm1"], block)}
        out.append(row)
    return out


def free_masses_of(payload: Mapping[str, Any]) -> List[float]:
    """The free atoms' masses a result's payload states -- its
    ``equilibrium.masses_amu`` at its ``free_atom_idxs`` -- refused by name
    where the payload states none, or none for a free atom: the modes were
    weighted by masses a result states beside its geometry, every atom's
    (§ 6.2)."""
    masses = (payload.get("equilibrium") or {}).get("masses_amu")
    if masses is None:
        raise ValueError("the result has modes and states no masses "
                         "(equilibrium.masses_amu): its derived values need "
                         "the masses the modes were weighted by")
    free = [int(i) for i in payload.get("free_atom_idxs") or ()]
    if any(not 0 <= i < len(masses) for i in free):
        raise ValueError(
            f"the result states {len(masses)} masses "
            f"(equilibrium.masses_amu) and a free atom at index {max(free)}: "
            f"every atom's mass is stated, in the user's order")
    return [float(masses[i]) for i in free]


def payload_with_derived(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """A result's payload with every derived value stated -- each mode's, and
    the ``modes_thermal`` block at the modes' temperatures (the payload's
    own where it states them, :func:`stated_temperatures`, else today's,
    `normal_modes.mode_temperatures`), ``None`` before the modes exist --
    what the one writer writes, whichever engine built the payload."""
    modes = payload.get("modes") or []
    if not modes:
        return {**payload, THERMAL_KEY: None}
    temperatures = mode_temperatures(
        (payload.get("thermo") or {}).get("temperature_K"),
        stated_temperatures(payload.get(THERMAL_KEY)))
    return {**payload,
            "modes": with_derived(modes, free_masses_of(payload)),
            THERMAL_KEY: thermal_block(modes, temperatures)}


def disagreements(payload: Mapping[str, Any],
                  masses_free_amu: Optional[Sequence[float]]) -> List[str]:
    """What a file's stored derived values say that their derivation does
    not -- one sentence per mode and key, a key not stated among them, and
    the ``modes_thermal`` block, each row checked at the temperatures the
    file states (the list is the file's own, never rebuilt); ``[]`` when
    every stored value is the derivation's.  ``masses_free_amu`` the free
    atoms' masses the file states (:func:`free_masses_of`), ``None`` before
    its modes exist."""
    modes = payload.get("modes") or []
    out: List[str] = []
    for m in modes:
        out += _probe_disagreements(m)
    for m, d in zip(modes, mode_derivations(modes, masses_free_amu)):
        for key in DERIVED_MODE_KEYS:
            if key not in m:
                out.append(f"mode {m.get('index_1based')}: {key} is not "
                           f"stated")
                continue
            found = _first_difference(m[key], d[key])
            if found is not None:
                at, stated, derived = found
                where = "".join(f"[{i}]" for i in at)
                out.append(f"mode {m.get('index_1based')}: {key}{where} is "
                           f"{stated!r}, its derivation {derived!r}")
    if modes:
        block = payload.get(THERMAL_KEY)
        if block is None:
            return out + [f"{THERMAL_KEY} is not stated"]
        try:
            stated_k = stated_temperatures(block)
            missing = [k for k in THERMAL_ROW_KEYS if block.get(k) is None]
            if missing:
                return out + [f"{THERMAL_KEY}.{k} is not stated"
                              for k in missing]
            # AT THE FILE'S OWN TEMPERATURES (§ 6.6), never rebuilt.
            temps = mode_temperatures(None, stated_k)
        except ValueError as e:
            return out + [str(e)]
        derived = thermal_block(modes, temps)
        for key in THERMAL_ROW_KEYS[1:]:
            found = _first_difference(block[key], derived[key])
            if found is None:
                continue
            at, stated, value = found
            said = f"{THERMAL_KEY}.{key}"
            if len(at) >= 1:
                said += f" of mode {modes[at[0]].get('index_1based')}"
            if len(at) >= 2:
                said += f" at {temps[at[1]]:g} K"
            out.append(f"{said} is {stated!r}, its derivation {value!r}"
                       if len(at) >= 2 else f"{said} is not its derivation")
    return out


def modes_disagreements(payload: Mapping[str, Any], *, masses_amu,
                        positions_ang, axis_kind: Sequence[str],
                        cell=None) -> List[str]:
    """WHAT A FILE'S MODES SAY THAT ITS FORCE CONSTANTS DO NOT
    (`engines/vibration.md` § 6.6) -- one sentence each: the modes'
    count, the removed motions', each mode's frequency and eigenvector, each
    mixed pair's; ``[]`` where the file's modes are the block's.  The force
    constants the file stores (`result_keys.FORCE_CONSTANTS_KEY`), the one
    harmonic path on them run again (`normal_modes.modes_of_block`) at
    ``masses_amu`` (every atom's, the file's), ``positions_ang`` (the
    geometry it states), its held atoms and the axes the engine computed
    on (``axis_kind``, with ``cell`` where one repeats), and its modes
    compared by what neither an eigenvector's sign nor a degenerate set's
    turn changes -- with ``O`` each stored mode's overlap with each of the
    path's in the mass metric: as many modes and the same removed motions;
    ``O O^T = I``; ``O diag(lambda') O^T`` the stored eigenvalues, within
    :data:`DERIVED_RTOL` of the largest (:func:`eigenvalues_agree`).
    ``[]`` for a file that stores no block, its modes not yet computed --
    the one guard."""
    import numpy as np
    # ASKED HERE, NOT AS THIS MODULE LOADS: `result_keys` asks this module's
    # keys as it loads.
    try:
        from .result_keys import FORCE_CONSTANTS_KEY
    except ImportError:                     # beside a job, in a bundle
        from result_keys import FORCE_CONSTANTS_KEY  # type: ignore
    block = payload.get(FORCE_CONSTANTS_KEY)
    if block is None:
        return []
    modes = payload.get("modes") or []
    free = [int(i) for i in payload["free_atom_idxs"]]
    masses = np.asarray(masses_amu, dtype=float)
    lam, L, patterns = modes_of_block(block, free, masses, positions_ang,
                                      tuple(axis_kind), cell=cell)
    words = "the force constants at the result's masses"
    if len(modes) != len(lam):
        return [f"the result reports {len(modes)} modes, {words} give "
                f"{len(lam)}"]
    out: List[str] = []
    stated = np.asarray((payload.get("removed_motions") or {}).get(
        "patterns") or [], dtype=float).reshape(-1, 3 * len(free))
    path_patterns = np.asarray(patterns, dtype=float).reshape(
        -1, 3 * len(free))
    if stated.shape[0] != path_patterns.shape[0]:
        out.append(f"the result removed {stated.shape[0]} whole-body "
                   f"motions, {words} remove {path_patterns.shape[0]}")
    elif stated.shape[0]:
        S = stated @ path_patterns.T
        if np.abs(S @ S.T - np.eye(S.shape[0])).max() > DERIVED_RTOL:
            out.append(f"removed_motions are not the motions {words} remove")
    m_free = masses[free]
    rows = np.asarray([m["eigenvector_canonical"] for m in modes],
                      dtype=float).reshape(len(modes), len(free), 3)
    overlap = np.einsum("a,nai,kai->nk", m_free, rows, L)
    lam_stated = eigenvalues_of([m["frequency_cm1"] for m in modes])
    largest = float(np.abs(lam).max()) if len(lam) else 0.0
    gram = overlap @ overlap.T
    rayleigh = overlap @ np.diag(lam) @ overlap.T
    numbers = [m.get("index_1based") for m in modes]
    for n, number in enumerate(numbers):
        if not eigenvalues_agree(rayleigh[n, n], lam_stated[n], largest):
            out.append(f"mode {number}: frequency_cm1 is "
                       f"{modes[n]['frequency_cm1']!r}, {words} give "
                       f"{float(frequencies_cm1([rayleigh[n, n]])[0])!r}")
        if abs(gram[n, n] - 1.0) > DERIVED_RTOL:
            out.append(
                f"mode {number}: eigenvector_canonical is not a mode of "
                f"{words} -- "
                + (f"{1.0 - gram[n, n]:.1e} of it lies outside them"
                   if gram[n, n] < 1.0 else
                   f"its mass-weighted length squared is "
                   f"{gram[n, n]:.7g}, not 1"))
    for n in range(len(modes)):
        for k in range(n + 1, len(modes)):
            if (abs(gram[n, k]) > DERIVED_RTOL
                    or not eigenvalues_agree(rayleigh[n, k], 0.0, largest)):
                out.append(f"modes {numbers[n]} and {numbers[k]} are mixed "
                           f"in {words}")
    return out


def sets_of(payload: Mapping[str, Any], *, masses_amu, positions_ang,
            species, axis_kind: Sequence[str],
            cell=None) -> List[Dict[str, Any]]:
    """THE MODES OF ONE FREQUENCY a result's stored modes make
    (`engines/vibration.md` § 4.5) -- their sets by the structure's
    symmetry (`normal_modes.degenerate_sets`) at ``masses_amu``,
    ``positions_ang`` and ``species`` (every atom's, the file's), its held
    atoms -- those not among its ``free_atom_idxs`` -- and the axes the
    engine computed on (``axis_kind``, with ``cell`` where one repeats),
    each set's mean frequency and spread from the stored frequencies, as
    the result states them (`normal_modes.degenerate_set_rows`): what the
    check on read compares a file's sets with (:func:`sets_disagreements`),
    and what a result that states none is read with
    (`spectra.results.FAMILY`)."""
    modes = payload["modes"]
    free = {int(i) for i in payload["free_atom_idxs"]}
    held = [i for i in range(len(species)) if i not in free]
    rows = [m["eigenvector_canonical"] for m in modes]
    return degenerate_set_rows(
        degenerate_sets(rows, masses_amu, positions_ang, held,
                        tuple(axis_kind), cell=cell, species=species)
        if rows else [],
        [m["frequency_cm1"] for m in modes])


def sets_disagreements(payload: Mapping[str, Any], *, masses_amu,
                       positions_ang, species, axis_kind: Sequence[str],
                       cell=None) -> List[str]:
    """WHAT A FILE'S DEGENERATE SETS SAY THAT ITS STRUCTURE AND MODES DO NOT
    (`engines/vibration.md` § 4.5, § 6.6): the sets read again from the
    stored modes (:func:`sets_of`, at the same arguments) -- one sentence
    where they differ, ``[]`` where they are the file's."""
    stated = payload["degenerate_sets"]
    derived = sets_of(payload, masses_amu=masses_amu,
                      positions_ang=positions_ang, species=species,
                      axis_kind=axis_kind, cell=cell)
    if [list(x["modes"]) for x in stated] != [x["modes"] for x in derived]:
        return [f"degenerate_sets are the modes "
                f"{[x['modes'] for x in stated]}, the structure's "
                f"symmetry makes them {[x['modes'] for x in derived]}"]
    out: List[str] = []
    for got, want in zip(stated, derived):
        for key in ("frequency_cm1", "spread_cm1"):
            if not _same(got[key], want[key], DERIVED_RTOL):
                out.append(f"the degenerate set of modes {want['modes']}: "
                           f"{key} is {got[key]!r}, its modes give "
                           f"{want[key]!r}")
    return out


def _probe_disagreements(m: Mapping[str, Any]) -> List[str]:
    """What a probed mode's block states of its derived values that their
    derivation does not (`vibration.PROBE_DERIVED_KEYS`,
    `engines/vibration-record.md` § 4) -- a key not stated among them; ``[]``
    for a mode not probed."""
    block = m.get("electronic_structure")
    if block is None:
        return []
    where = f"mode {m.get('index_1based')}: electronic_structure"
    missing = [k for k in PROBE_DERIVED_KEYS if k not in block]
    if missing:
        return [f"{where}.{k} is not stated" for k in missing]
    try:
        derived = probe_derivations(m["frequency_cm1"], block)
    except (KeyError, TypeError, ValueError) as e:
        return [f"{where} does not derive: {e}"]
    out = []
    for key in PROBE_DERIVED_KEYS:
        found = _first_difference(block[key], derived[key])
        if found is not None:
            at, stated, value = found
            out.append(f"{where}.{key}{''.join(f'[{i}]' for i in at)} is "
                       f"{stated!r}, its derivation {value!r}")
    return out


def _first_difference(a: Any, b: Any, at: tuple = ()):
    """Where ``a`` and ``b`` first differ (:func:`_same`, list by list) --
    ``(indices, a's value, b's value)`` -- or ``None`` where they are the
    same: what a refusal names, not two whole lists."""
    if (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)):
        for i, (x, y) in enumerate(zip(a, b)):
            found = _first_difference(x, y, at + (i,))
            if found is not None:
                return found
        return None
    return None if _same(a, b, DERIVED_RTOL) else (at, a, b)


def _same(a: Any, b: Any, rtol: float) -> bool:
    """``a`` and ``b`` the same value: equal when not numbers (``None``,
    true/false, text), within ``rtol`` when numbers -- or closer than
    :data:`DERIVED_FLOOR` -- element by element when lists."""
    if isinstance(a, list) or isinstance(b, list):
        return (isinstance(a, list) and isinstance(b, list)
                and len(a) == len(b)
                and all(_same(x, y, rtol) for x, y in zip(a, b)))
    if (isinstance(a, bool) or isinstance(b, bool) or a is None or b is None
            or not isinstance(a, (int, float))
            or not isinstance(b, (int, float))):
        return a == b
    return math.isclose(float(a), float(b), rel_tol=rtol,
                        abs_tol=DERIVED_FLOOR)


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.spectra.activity",
                "molbuilder.oscillator", "molbuilder.vibration",
                "molbuilder.spectra.normal_modes",
                "molbuilder.spectra.result_keys")
