"""A vibration's result, ``<label>.spectra.json`` -- its record, its one
reader's gates, and the blocks both routes write it from.

MODULE  spectra.results (L2; numpy and its siblings, two ways -- it travels
        beside the job in both bundles, `runwrap.members`)

Pinned by `engines/vibration.md` § 6 (the result file).  Three dataclasses
the record is made of:

  * :class:`ModeElectronicStructure` -- the per-mode probe's block: the
    orbital window's energies and the SCF energy at each node of the
    mode's thermal state (`engines/vibration-record.md` § 4).  Populated only
    for a mode the probe's selection picked.
  * :class:`ModeData` -- one vibrational mode: frequency, eigenvector
    (free atoms only), its two strengths where computed, and the optional
    :class:`ModeElectronicStructure`.
  * :class:`SpectraResults` -- the complete result of a vibration run:
    metadata, equilibrium reference, list of modes, methods text,
    bibliography keys, and the per-phase status flags.

These are the **engine-agnostic** result shape -- the parser
populates them from a ``.spectra.json`` regardless of which engine
produced it.

All three carry ``to_dict()`` / ``from_dict()`` for JSON round-trip
because the on-disk format (``<job>.spectra.json``), the
``/api/spectra/*`` HTTP responses, and the in-memory typed shape
share one schema -- the dataclass is the canonical structure, the
dict is its wire encoding.  numpy arrays serialise as nested
Python lists (round-trip via :func:`numpy.asarray`).

Type discipline: every numpy field is converted to ``dtype=float``
and shape-validated in ``__post_init__``: an int array or a
list-of-lists is converted, a complex one or a wrong shape refused at
construction, not 100 lines downstream when a caller assumes the float
type.

Equality: ``a == b`` raises ``TypeError`` on all three dataclasses.
Scientific comparison of two spectra is never a yes/no question --
the real questions are "what's the Δfrequency at each mode?",
"max ΔHOMO shift?", "is the spectrum converged within tolerance
X cm⁻¹?".  None of those are bool-valued, so a comparison is made field
by field.

Beside the three, and no part of the file the parser reads: the one
assembly of the modes both routes store, :func:`result_modes` ->
:class:`ResultModes` (`engines/vibration.md` § 4.5) -- the one harmonic
path and the steps after it, every row in the user order; and the blocks
both routes write a result from -- the equilibrium's
(:func:`equilibrium_block`), the relaxation's (:func:`relaxation_block`),
with the one rule the geometry's forces are judged by
(:func:`judged_force`) and the warning a geometry off its stationary point
carries (:func:`not_stationary_words`), and the one decider of what the
Hessian covered (:func:`hessian_scope_of`).  What each returns is handed to
the route that called it, which writes it under the record's own keys
(§ 6.2).  And where each phase stands, from what the result holds and its
run's state -- the one door every reader of the phase underway asks
(:func:`phases_of` -> :class:`Phases`, `engines/vibration.md` § 4.9).

Schema version: :data:`SCHEMA_VERSION`; every version from the floor read
by key (:data:`FAMILY`, `execution/job-contracts.md` § 6.1b).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from types import SimpleNamespace
from typing import (Any, Dict, List, Mapping, NamedTuple, Optional, Sequence,
                    Tuple)

import numpy as np

# TWO WAYS, because this module travels beside the SIESTA vibration's steps
# and the PySCF
# script (`runwrap.members`).
try:                                        # inside molbuilder
    from .derived import (DERIVED_MODE_KEYS, THERMAL_KEY, disagreements,
                          free_masses_of, modes_disagreements,
                          payload_with_derived, sets_of,
                          sets_disagreements, stated_temperatures,
                          thermal_block, with_derived)
    from .normal_modes import (DEGENERATE_SET_KEYS, degenerate_set_rows,
                               degenerate_sets, display_form, free_block,
                               frequencies_cm1,
                               mode_temperatures, signs_fixed,
                               vibrational_modes)
    from .result_keys import (CALL_STATES_RETIRED, CHARGE_STEP_KEYS,
                              EQUILIBRIUM_KEYS, ES_KEYS,
                              FORCE_CONSTANTS_KEY, MODE_KEYS, OPTICAL_KEYS,
                              OPTICAL_MODE_KEYS, OPTICAL_STEP_KEYS,
                              PARTIAL_CHARGES_KEYS, REFUSED_WAY, RESULT_KEYS,
                              STATED_WHERE_KNOWN)
    from ..vibration import (PROBE_DERIVED_KEYS, RAMAN_STEP_FORCE_CONSTANT,
                             DegenerateSet, Mode, Vibration, is_imaginary,
                             raman_step_fraction)
    from ..atom_permutation import (MAP_KEY, AtomIndexMap, Permutation,
                                    free_atoms, map_rows_to_user_order)
    from ..persist import (RESULT_WRITTEN_BY, Family, KeyChange, Retired,
                           check_keys)
    from ..parse.contract import ending_unstated_row
    from ..structure import Structure as _Structure
    from ..parse.engines.siesta_grammar import (CHARGE_PARTITIONS,
                                                FC_STEP_PATTERN,
                                                fc_step_count)
    from ..parse.engines._run_ending import (DONE, FAILED, LEFT_OUT,
                                             NOT_DONE, NOT_RUN)
    from ..runfiles import ROLE_SPECTRA
except ImportError:                         # beside a job, in a bundle
    from derived import (  # type: ignore[no-redef]
        DERIVED_MODE_KEYS, THERMAL_KEY, disagreements, free_masses_of,
        modes_disagreements, payload_with_derived, sets_of,
        sets_disagreements, stated_temperatures, thermal_block,
        with_derived)
    from normal_modes import (  # type: ignore[no-redef]
        DEGENERATE_SET_KEYS, degenerate_set_rows, degenerate_sets,
        display_form, free_block,
        frequencies_cm1, mode_temperatures, signs_fixed, vibrational_modes)
    from result_keys import (  # type: ignore[no-redef]
        CALL_STATES_RETIRED, CHARGE_STEP_KEYS, EQUILIBRIUM_KEYS, ES_KEYS,
        FORCE_CONSTANTS_KEY,
        MODE_KEYS, OPTICAL_KEYS, OPTICAL_MODE_KEYS,
        OPTICAL_STEP_KEYS, PARTIAL_CHARGES_KEYS, REFUSED_WAY, RESULT_KEYS,
        STATED_WHERE_KNOWN)
    from vibration import (  # type: ignore[no-redef]
        PROBE_DERIVED_KEYS, RAMAN_STEP_FORCE_CONSTANT, DegenerateSet, Mode,
        Vibration, is_imaginary, raman_step_fraction)
    from atom_permutation import (  # type: ignore[no-redef]
        MAP_KEY, AtomIndexMap, Permutation, free_atoms,
        map_rows_to_user_order)
    from persist import (  # type: ignore[no-redef]
        RESULT_WRITTEN_BY, Family, KeyChange, Retired, check_keys)
    from contract import ending_unstated_row  # type: ignore[no-redef]
    from structure import Structure as _Structure  # type: ignore[no-redef]
    from siesta_grammar import (  # type: ignore[no-redef]
        CHARGE_PARTITIONS, FC_STEP_PATTERN, fc_step_count)
    from _run_ending import (  # type: ignore[no-redef]
        DONE, FAILED, LEFT_OUT, NOT_DONE, NOT_RUN)
    from runfiles import ROLE_SPECTRA  # type: ignore[no-redef]


#: THE ON-DISK JSON SHAPE'S VERSION (`engines/vibration.md` § 6.1): this
#: molbuilder writes it, and reads every version from the floor by key
#: (:data:`FAMILY`).  19: the modes of one frequency (`degenerate_sets`,
#: § 4.5) and each mode's polarizability change (§ 6.3).
SCHEMA_VERSION = 19


def _derived_again(modes, payload):
    """EVERY VALUE A MODE'S ROW DERIVES, worked out again by the rule its
    writer uses (`spectra.derived.payload_with_derived`) -- its
    ``modes_thermal`` with them (`execution/job-contracts.md` § 6.1b: a
    derived value is worked out, never optional)."""
    got = payload_with_derived(payload)
    payload[THERMAL_KEY] = got[THERMAL_KEY]
    return got["modes"]


def _sets_of_its_modes(_absent, payload):
    """THE MODES OF ONE FREQUENCY of a result that states none, worked out
    from its modes and its structure by the rule its reader checks them
    with (`derived.sets_of`, at the axes its engine computed on,
    :func:`computed_on`); none where it has no modes yet."""
    if not payload.get("modes"):
        return []
    s = _Structure.from_dict(payload["structure"])
    kinds, cell = computed_on(str(payload["engine"]), s)
    return sets_of(payload, masses_amu=payload["equilibrium"]["masses_amu"],
                   positions_ang=np.asarray(s.positions, dtype=float),
                   species=list(s.elements), axis_kind=kinds, cell=cell)


def _listed_by_user_index(_absent, payload):
    """A RESULT WRITTEN BEFORE ITS ATOM INDEX MAP (version 10, 2.32.0), its
    map as 2.32.0's reader made it: listed by user index -- the result was
    in the user order -- its engine index its stages' deck's, which the file
    alone does not state (`model/atom-index.md` § 5.2, F3)."""
    return AtomIndexMap.of_user_structure(
        int(payload["n_atoms_total"]),
        said=("written before 2.32.0: its engine index is its stages' "
              "deck's")).to_dict()


def _holds_modes(payload) -> bool:
    """Whether the result holds a mode -- one written before its modes
    were (a run's frequencies phase not done) holds none, so nothing of a
    mode is worked out for it."""
    return bool(payload.get("modes"))


def _holds_a_probe(payload) -> bool:
    """Whether a mode of the result holds a probe's block."""
    return any(isinstance(m, Mapping)
               and m.get("electronic_structure") is not None
               for m in payload.get("modes") or ())


#: THE RAMAN STEP OF A FILE WRITTEN BEFORE ITS RULE WAS A CHOICE -- a
#: *dated* key (`execution/job-contracts.md` § 6.1b): the force-constant
#: step, the only rule there was (:func:`dated_step_row`).
DATED_STEP = {"rule": RAMAN_STEP_FORCE_CONSTANT, "zero_point_fraction": None}


def dated_step_row(path, since, read) -> KeyChange:
    """THE ROW OF A FILE THAT STATES NO RAMAN STEP -- written before its
    rule was a choice, so the step it was taken by is :data:`DATED_STEP`
    (`execution/job-contracts.md` § 6.1b, its row): the one row of the
    vibration result's family (:data:`FAMILY`) and the optical calls' file's
    (`spectra.optical_data.FAMILY`), its words here once.  ``path`` the
    key the family states the step under, ``since`` its version that
    states it, ``read`` what that key takes -- the step, or its rule."""
    return KeyChange(path=path, since=since, absent=True, read=read,
                     held="the Raman step was the force-constant step, the "
                          "only rule there was",
                     read_words="read as the force-constant step")


#: THE RESULT'S FLOOR, its own version: 9 (molbuilder 2.14.0), when it took
#: its present layout -- the structure stated whole (``structure``), the
#: atoms' elements and positions no longer the equilibrium's
#: (`execution/job-contracts.md` § 6.1b, the floors; the version audit's
#: table).  Every key a version since changed is a row or a key added
#: below.
OLDEST_VERSION = 9

#: WHAT THE RESULT'S READER DECLARES OF ITS FILE (`execution/
#: job-contracts.md` § 6.1b), read by the one door, `persist.by_key`, at
#: each of its file's doors (`sidecars.spectra.parse_spectra_json`,
#: `spectra.datafile.read_spectra_data`): its floor, each key added since
#: with the version it came in, each key a version changed as a row -- how
#: an older result is read, each row saying it -- and the keys retired,
#: said and not read.
FAMILY = Family(
    name=ROLE_SPECTRA, current=SCHEMA_VERSION, whole_number=True,
    written_by_key=RESULT_WRITTEN_BY, oldest=OLDEST_VERSION,
    oldest_way=REFUSED_WAY,
    added={"partial_charges": 11,
           "modes[].dipole_derivative_d_per_ang_amu12": 12,
           "optical": 13, THERMAL_KEY: 15, FORCE_CONSTANTS_KEY: 17,
           "modes[].polarizability_derivative_ang2_per_amu12": 19},
    changes=(
        KeyChange(path=MAP_KEY, since=10, absent=True,
                  held="it stated no atom index map: it was in the user "
                       "order",
                  read=_listed_by_user_index,
                  read_words="read as listed by user index, as 2.32.0's "
                             "reader made it"),
        KeyChange(path="modes[].electronic_structure", since=16,
                  held="a PySCF mode's probe was measured at a fixed push, "
                       "not at the nodes of its thermal state",
                  read=lambda block, _p: None, read_words="said, not read",
                  when=_holds_a_probe),
        dated_step_row("optical.step", 18,
                       lambda _absent, _p: dict(DATED_STEP)),
        KeyChange(path="modes", since=18,
                  held="its activity verdicts followed the widest-gap rule "
                       "(and before version 15 it stated none of the values "
                       "a mode's row derives)",
                  read=_derived_again,
                  read_words="every derived value worked out again by "
                             "today's rule",
                  when=_holds_modes),
        KeyChange(path="degenerate_sets", since=19, absent=True,
                  held="it stated no degenerate sets",
                  read=_sets_of_its_modes,
                  read_words="worked out from its modes and structure"),
        ending_unstated_row("relaxation.record",
                            held="the relax call's output file's own "
                                 "ending"),
    ),
    retired={path: Retired(CALL_STATES_RETIRED)
             for path in ("optical.reference", "optical.modes[].plus",
                          "optical.modes[].minus")})


#: THE KEYS A MODE'S ROW AND ITS PROBE'S BLOCK STATE, each read by its name
#: (`engines/vibration.md` § 6.3, § 6.7) -- every key but the derived
#: values, whose absence the derivation's check refuses in its own words
#: (`derived.disagreements`: *mode 3: has_imag is not stated*).
_MODE_STATED = sorted(MODE_KEYS - set(DERIVED_MODE_KEYS))
#: WHAT EVERY MODE'S ROW STATES FROM THE FLOOR ON -- its stated keys but
#: those added since (:data:`FAMILY`'s ``added``).
_MODE_NEEDED = [k for k in _MODE_STATED
                if f"modes[].{k}" not in FAMILY.added]
_PROBE_STATED = sorted(ES_KEYS - set(PROBE_DERIVED_KEYS))


# WHAT THE RESULT HOLDS OF EACH PHASE -- each phase's flag, carried on
# :class:`SpectraResults` and written in the JSON (`engines/vibration.md`
# § 4.9): one home the writers, the reader and the page read.  Which phase
# is underway is never a flag: it is the run's state.

PHASE_EMPTY    = "empty"     # asked, not held whole yet
PHASE_COMPLETE = "complete"  # held whole
#: A phase the description never asked for -- written from the first
#: write and never changed, so *nothing was asked* cannot be read as
#: *nothing yet* (empty) or *done with nothing behind it* (complete).
#: Terminal: the viewer counts it finished (`engines/vibration.md` § 4.9).
PHASE_NOT_REQUESTED = "not requested"

#: THE PHASES IN THE ORDER A RUN TAKES THEM, Phase 3's sweep one step -- its
#: Raman and the infrared it carries (`engines/vibration.md` § 4.9).
PHASE_STEPS = (("relaxation",), ("frequencies",), ("raman", "ir"), ("es",))

#: WHERE A PHASE STANDS (:func:`phases_of`): its flag `complete` or `not
#: requested`; its run running, the first step the result does not hold
#: yet; its run running, a step after that one -- or its run queued, every
#: phase it does not hold; or not held, its run neither -- stopped or ended
#: short of it, or no run's state handed.
HELD, UNDERWAY, TO_COME, NOT_HELD = "held", "underway", "to come", "not held"

#: A PHASE UNDERWAY, AS A PAGE SAYS IT -- its dot, its summary row.
UNDERWAY_SAID = "running"


@dataclass(frozen=True)
class PhaseStanding:
    """ONE PHASE'S STANDING (:func:`phases_of`): ``phase`` its name,
    ``standing`` one of :data:`HELD`, :data:`UNDERWAY`, :data:`TO_COME`,
    :data:`NOT_HELD`, ``flag`` the result's own word for it
    (``phase_<name>``)."""
    phase: str
    standing: str
    flag: str

    @property
    def yet(self) -> bool:
        """Whether it is underway or still to come -- what a sentence says
        *yet* of."""
        return self.standing in (UNDERWAY, TO_COME)

    @property
    def said(self) -> str:
        """The phase as a page says it: *running* where it is underway,
        else its flag where held, else *empty*."""
        if self.standing == UNDERWAY:
            return UNDERWAY_SAID
        return self.flag if self.standing == HELD else PHASE_EMPTY

    def to_wire(self) -> Dict[str, Any]:
        return {"standing": self.standing, "said": self.said,
                "yet": self.yet}


@dataclass(frozen=True)
class Phases:
    """WHERE EACH PHASE OF A RESULT STANDS (:func:`phases_of`): ``each``, a
    :class:`PhaseStanding` per phase in the order a run takes them
    (:data:`PHASE_STEPS`)."""
    each: Tuple[PhaseStanding, ...]

    def of(self, phase: str) -> PhaseStanding:
        return next(p for p in self.each if p.phase == phase)

    @property
    def underway(self) -> Tuple[str, ...]:
        """The phases underway, in order -- none where the run is not
        running."""
        return tuple(p.phase for p in self.each if p.standing == UNDERWAY)

    @property
    def whole(self) -> bool:
        """Whether the result holds every phase."""
        return all(p.standing == HELD for p in self.each)

    def to_wire(self) -> Dict[str, Any]:
        """As the Spectra load serves it (`web/web-api.md` § 5a)."""
        return {"each": {p.phase: p.to_wire() for p in self.each},
                "underway": list(self.underway), "whole": self.whole}


def phases_of(result, run_state: Optional[str]) -> Phases:
    """WHERE EACH PHASE OF ``result`` STANDS (`engines/vibration.md` § 4.9;
    the person, 2026-12-31: *"One shared function"*) -- the one door every
    reader of the phase underway asks: the Spectra load, which serves it
    and the page draws, and every sentence that says *yet*.  Never a flag:
    a phase is held where its flag is `complete` or `not requested`, any
    other word not held; while ``run_state`` -- the run's state as its door
    answers it, ``None`` none handed -- is `running`, the first step of
    :data:`PHASE_STEPS` the result does not hold is underway and the
    unheld phases after it still to come; while it is `queued` -- its result
    written by its launch before its job started
    (`engines/vibration-siesta-run.md` § 8) -- none underway, each phase it
    does not hold still to come; a run in any other state has none
    underway, each phase it does not hold *not held*."""
    running = run_state == "running"
    each, open_step = [], None
    for n, step in enumerate(PHASE_STEPS):
        for phase in step:
            flag = str(getattr(result, f"phase_{phase}"))
            if flag in (PHASE_COMPLETE, PHASE_NOT_REQUESTED):
                standing = HELD
            elif run_state == "queued":
                standing = TO_COME
            elif not running:
                standing = NOT_HELD
            else:
                open_step = n if open_step is None else open_step
                standing = UNDERWAY if open_step == n else TO_COME
            each.append(PhaseStanding(phase, standing, flag))
    return Phases(tuple(each))


def result_facts(run, names, reading) -> Optional[Dict[str, Any]]:
    """A VIBRATION RUN'S RESULT'S FACTS -- both pairs' ``result_facts`` part
    (the kind table; `execution/monitor-plugins.md` § 5; `web/results.md`
    § 2.4): how many modes the result at ``run``'s root holds, and whether it
    holds its infrared and its Raman (:func:`phases_of`) -- ``None`` while
    there is no result, or none with a mode.  As the file states them
    (`sidecars.spectra.stated_result`), computed by nothing.  ``reading``, the run's output
    as the monitor reads it, is never asked: the result has a file."""
    path = Path(run) / names.name(ROLE_SPECTRA)
    if not path.is_file():
        return None
    try:                                    # inside molbuilder
        from ..sidecars.spectra import stated_result
    except ImportError:                     # beside a job, in a bundle
        from spectra_sidecar import (  # type: ignore[no-redef]
            stated_result)
    result = stated_result(path)
    if not result["modes"]:
        return None
    held = {p.phase for p in phases_of(SimpleNamespace(**result), None).each
            if p.standing == HELD and p.flag == PHASE_COMPLETE}
    return {"modes": len(result["modes"]), "ir": "ir" in held,
            "raman": "raman" in held}


#: HOW A RESULT'S STRENGTHS WERE OBTAINED, for the run as a whole
#: (`engines/vibration.md` § 4.6): each route word the engine's own road
#: writes, read by the Methods paragraph and the Raman view; checked at
#: ``__post_init__``.
ROUTE_ANALYTIC = "analytic"
ROUTE_FINITE_DIFFERENCE = "finite-difference"
ROUTE_CHARGES = "charges"
ROUTE_OPTICAL = "optical"
ROUTE_NONE = "none"
#: ...the infrared's, dmu/dR (:attr:`SpectraResults.ir_route`), and the
#: Raman's, dalpha/dR (:attr:`SpectraResults.raman_route`).
IR_ROUTES = (ROUTE_ANALYTIC, ROUTE_FINITE_DIFFERENCE, ROUTE_CHARGES,
             ROUTE_NONE)
RAMAN_ROUTES = (ROUTE_FINITE_DIFFERENCE, ROUTE_OPTICAL, ROUTE_NONE)


def finite_or_none(values):
    """``values`` -- orbital energies -- as a list, each NaN or infinity as
    ``None``: what a result holds where one is not finite
    (`engines/vibration.md` § 6.4), since
    `sidecars.spectra.write_spectra_payload` refuses one."""
    return [float(x) if math.isfinite(x) else None
            for x in np.asarray(values, dtype=float)]


def _reject_complex_then_asarray(value, *, field: str) -> np.ndarray:
    """Convert ``value`` to a float ndarray, raising ``TypeError`` if the
    input is complex.

    Plain ``np.asarray(complex_input, dtype=float)`` drops the imaginary
    part with only a numpy ComplexWarning -- the `__post_init__` then sees
    a clean real array and the data is lost without a word.  The result
    file holds real numbers only, so a complex input is a writer's error
    (or a hand-edited file gone wrong), refused by name.
    """
    arr = np.asarray(value)
    if np.iscomplexobj(arr):
        raise TypeError(
            f"{field}: the result holds real numbers, not complex ones (the "
            f"imaginary part would be dropped without a word).  A complex "
            f"tensor is written as paired (re, im) real arrays.  Got "
            f"dtype={arr.dtype}."
        )
    return np.asarray(arr, dtype=float)


def _no_equality(self, other):  # noqa: ARG001
    """Shared explicit ``__eq__`` that refuses bool comparison.

    Used by all three dataclasses so an accidental ``a == b`` is refused
    by name instead of either (a) producing the numpy ambiguous-truth-value
    TypeError on the embedded ndarrays, or (b) giving a misleading False
    when the question was "is the spectrum converged".
    """
    raise TypeError(
        f"{type(self).__name__} equality is intentionally undefined. "
        "Comparing two spectra is never a yes/no question; the "
        "scientific operations are Δfrequency / Δactivity / "
        "Δ(HOMO,LUMO) per mode -- compare field by field "
        "(np.testing.assert_allclose on arrays, pytest.approx on "
        "scalars)."
    )


# --------------------------------------------------------------------- #
#  Per-mode electronic structure                                        #
# --------------------------------------------------------------------- #


#: THE WORDS THAT TAKE A MODE OUT OF THE MODES COMPUTED, a side's call's
#: (`engines/vibration-raman.md` § 3.2, *the modes computed*): *left out*,
#: *failed*, *not run* -- a side that has no result and will have none in
#: its run; a side *not done* stays computed, computing while its run
#: goes.
_NOT_COMPUTED = (LEFT_OUT, FAILED, NOT_RUN)
#: ...AND THOSE OF A SIDE THAT HAS RUN.
_HAS_RUN = (DONE, NOT_DONE)


def _side_words(optical: Mapping[str, Any], states) -> List[tuple]:
    """Each mode an optical citation cites, with its two sides' words as the
    run's calls answer them -- ``states``, `siesta.vibration_phases.
    side_states`' ``{(mode, side): word}`` -- ``[(mode, (plus, minus))]``, a
    side no call answers ``None``."""
    return [(int(r["mode"]), (states.get((int(r["mode"]), +1)),
                              states.get((int(r["mode"]), -1))))
            for r in optical.get("modes") or []]


def modes_computed(optical: Mapping[str, Any], states, *,
                   kept: bool = False) -> List[int]:
    """THE MODES AN OPTICAL CITATION COMPUTED -- or computes, while its run
    goes: each mode it cites none of whose sides is *left out*, *failed* or
    *not run* as the run's calls answer them (``states``,
    `siesta.vibration_phases.side_states`; `engines/vibration-raman.md`
    § 3.2) -- a mode with a side never run has no strength.  Every word about
    the modes pushed names these, never a mode left out or never run: the
    step's words, the Methods sentence.  ``kept``, for a sentence the
    result's file keeps: only the modes whose both sides have run -- a job
    stopped before the rest writes nothing more, and the file says of none
    of them that it was pushed."""
    return [m for m, sides in _side_words(optical, states)
            if (all(w in _HAS_RUN for w in sides) if kept else
                not any(w in _NOT_COMPUTED for w in sides))]


def modes_left_out(optical: Mapping[str, Any], states) -> List[int]:
    """THE MODES AN OPTICAL CITATION'S RUN LEFT OUT -- a side of each *left
    out* as the run's calls answer it (``states``), its weight 0
    (`engines/vibration-raman.md` § 3): the modes the Methods sentence names
    left out."""
    return [m for m, sides in _side_words(optical, states)
            if LEFT_OUT in sides]


def none_on(optical: Mapping[str, Any], states) -> bool:
    """WHETHER AN OPTICAL CITATION'S EVERY CALL WAS LEFT OUT -- the
    equilibrium and every mode's both sides, as the run's calls answer them
    (``states``), its run ended with no mode on
    (`engines/vibration-raman.md` § 3): no optical calculation ran."""
    return (states.get((None, 0)) == LEFT_OUT
            and not modes_computed(optical, states))


#: THE PARTITIONS a result's charges may state (`engines/vibration.md`
#: § 5.10 ②, `science/vibrational-optical-response.md` § 1a).
PARTITIONS = tuple(p.name for p in CHARGE_PARTITIONS)


def checked_partial_charges(block: Mapping[str, Any], n_atoms: int,
                            free_atom_idxs: Sequence[int], *,
                            where: str = "SpectraResults.partial_charges"
                            ) -> Dict[str, Any]:
    """A result's ``partial_charges``, checked and in its one shape:
    ``{displacement_ang, steps, charges_e}`` -- the steps the force-constant
    run's own (the reference, then each free atom along x, y, z, side -1
    before +1, SIESTA's order, `siesta_grammar.FC_STEP_PATTERN`), every
    partition one
    of :data:`PARTITIONS` with one finite charge per atom at every step.
    Refused by name otherwise (`engines/vibration.md` § 6.7) -- ``where``
    naming the file where one was read (`persist.file_label`)."""
    check_keys(where, block, sorted(PARTIAL_CHARGES_KEYS))
    delta = float(block.get("displacement_ang", "nan"))
    if not (math.isfinite(delta) and delta > 0):
        raise ValueError(f"{where}: displacement_ang must be a positive "
                         f"number of Angstrom, not {block.get('displacement_ang')!r}")
    steps = [dict(s) for s in block.get("steps") or ()]
    free = sorted(int(i) for i in free_atom_idxs)
    expected = fc_step_count(len(free))
    if len(steps) != expected:
        raise ValueError(f"{where}: {len(steps)} steps; the force-constant "
                         f"run over {len(free)} free atom(s) takes "
                         f"{expected}")
    for s in steps:
        check_keys(f"{where}.steps", s, sorted(CHARGE_STEP_KEYS))
    if (steps[0].get("atom"), steps[0].get("axis"),
            steps[0].get("side")) != (None, None, 0):
        raise ValueError(f"{where}: step 0 is the reference geometry "
                         f"{{atom: null, axis: null, side: 0}}, not {steps[0]}")
    moved = []
    per_atom = len(FC_STEP_PATTERN)
    for k in range(len(free)):
        first = 1 + per_atom * k
        group = steps[first: first + per_atom]
        atoms = {s.get("atom") for s in group}
        pattern = tuple((s.get("axis"), s.get("side")) for s in group)
        if len(atoms) != 1 or pattern != FC_STEP_PATTERN:
            raise ValueError(f"{where}: steps {first}..{first + per_atom - 1} "
                             f"are not one atom along x, y, z, side -1 "
                             f"before +1: {group}")
        moved.append(int(group[0]["atom"]))
    if sorted(moved) != free:
        raise ValueError(f"{where}: the steps move atoms {sorted(moved)}; "
                         f"the free atoms are {free}")
    charges = dict(block.get("charges_e") or {})
    if not charges or any(p not in PARTITIONS for p in charges):
        raise ValueError(f"{where}: charges_e names {sorted(charges)}; "
                         f"a partition is one of {list(PARTITIONS)}")
    out = {}
    for name, rows in charges.items():
        arr = np.asarray(rows, dtype=float)
        if arr.shape != (len(steps), int(n_atoms)) or not np.all(
                np.isfinite(arr)):
            raise ValueError(f"{where}: charges_e.{name} must be one finite "
                             f"charge per atom ({n_atoms}) at every step "
                             f"({len(steps)}); it is {arr.shape}")
        out[name] = arr.tolist()
    return {"displacement_ang": delta,
            "steps": [{"atom": (None if s["atom"] is None else int(s["atom"])),
                       "axis": s["axis"], "side": int(s["side"])}
                      for s in steps],
            "charges_e": {p: out[p] for p in PARTITIONS if p in out}}


def checked_optical(block: Mapping[str, Any], *,
                    where: str = "SpectraResults.optical") -> Dict[str, Any]:
    """A result's ``optical`` citation, checked and in its one shape
    (`engines/vibration.md` § 6.2): ``data_file`` the optical calls' data
    file's name, ``data_sha256`` its bytes' (``None`` before it exists),
    ``direction`` the light's three components, ``displacement_ang`` ``δ``,
    ``step`` the Raman step ``{rule, zero_point_fraction}`` (the rule
    each mode's ``δQ`` was taken by, and ``f`` under the zero-point one),
    ``selection`` as asked and as applied, and ``modes`` -- one row per mode
    the selection applied, ``{mode, frequency_cm1, dq_amu12_ang}``; each
    call's state is its run's, never the citation's (`engines/
    vibration-siesta-run.md` § 8).  A key not here, or one missing -- in the
    block or a mode row -- a direction not three numbers or no ``δ`` is
    refused by name -- ``where`` naming the file where one was read
    (`persist.file_label`)."""
    check_keys(where, block, sorted(OPTICAL_KEYS))
    for m in block.get("modes") or ():
        check_keys(f"{where}.modes", m, sorted(OPTICAL_MODE_KEYS))
    if block.get("displacement_ang") is None:
        raise ValueError(f"{where} states no displacement_ang -- the "
                         f"force constants' step the frames were moved by")
    step = block.get("step")
    if not isinstance(step, Mapping):
        raise ValueError(f"{where}.step is the Raman step {{rule, "
                         f"zero_point_fraction}}, not {step!r}")
    check_keys(f"{where}.step", step, sorted(OPTICAL_STEP_KEYS))
    # THE STEP'S SHAPE BY ITS ONE CHECK (`vibration.raman_step_fraction`):
    # a rule of the two, a positive fraction under the zero-point one ...
    try:
        fraction = raman_step_fraction(step.get("rule"),
                                       step.get("zero_point_fraction"))
    except ValueError as e:
        raise ValueError(f"{where}.step: {e}") from None
    # ... and the RECORD'S OWN CONDITION beside it: the citation states the
    # step it took, so no fraction stands under the force-constant rule,
    # which reads none.
    if fraction is None and step.get("zero_point_fraction") is not None:
        raise ValueError(f"{where}.step: the force-constant step takes no "
                         f"zero-point fraction -- not {step!r}")
    direction = [float(x) for x in block.get("direction") or ()]
    if len(direction) != 3:
        raise ValueError(f"{where}.direction is three components, not "
                         f"{block.get('direction')!r}")
    return {"data_file": str(block["data_file"]),
            "data_sha256": (None if block.get("data_sha256") is None
                            else str(block["data_sha256"])),
            "direction": direction,
            "displacement_ang": float(block["displacement_ang"]),
            "step": {"rule": str(step["rule"]),
                     "zero_point_fraction": fraction},
            "selection": (None if block.get("selection") is None
                          else dict(block["selection"])),
            "modes": [{"mode": int(m["mode"]),
                       "frequency_cm1": float(m["frequency_cm1"]),
                       "dq_amu12_ang": float(m["dq_amu12_ang"])}
                      for m in block.get("modes") or ()]}


def _optical_read(d: Mapping[str, Any], label: str) -> Optional[Dict[str, Any]]:
    """A file's ``optical``: ``None`` where it states none; a stated block
    judged by :func:`checked_optical`, what it says naming the file
    (``label``)."""
    where = f"{label}: optical"
    block = d.get("optical")
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise ValueError(f"{where} is a block, not {block!r}")
    return checked_optical(block, where=where)


def _partial_charges_read(d: Mapping[str, Any],
                          label: str) -> Optional[Dict[str, Any]]:
    """A file's ``partial_charges``: ``None`` where it states none; a stated
    block whatever it holds judged by :func:`checked_partial_charges` --
    never read as absent (`engines/vibration.md` § 6.2) -- what it says
    naming the file (``label``)."""
    where = f"{label}: partial_charges"
    block = d.get("partial_charges")
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise ValueError(f"{where} is a block "
                         f"{{displacement_ang, steps, charges_e}}, not "
                         f"{block!r}")
    return checked_partial_charges(
        block, int(d["n_atoms_total"]),
        [int(i) for i in d["free_atom_idxs"]], where=where)


def _node_row(row, what: str, n: Optional[int]):
    """A node's row as a block states it: ``None`` -- a node whose SCF did
    not converge -- or a list of ``n`` entries (any length where ``n`` is
    ``None``), refused by name otherwise."""
    if row is None:
        return None
    if not isinstance(row, (list, tuple)) or (n is not None and len(row) != n):
        raise ValueError(f"ModeElectronicStructure.{what}: a node's row is "
                         f"null (its SCF failed) or one entry per orbital "
                         f"of the window ({n}); got {row!r}")
    return list(row)


@dataclass(eq=False)
class ModeElectronicStructure:
    """THE PROBE'S BLOCK FOR ONE MODE (`engines/vibration-record.md` § 4): what
    the deck records at each node of the mode's thermal state, node 0 the
    equilibrium -- ``state`` the state the nodes are of (its record,
    `vibration.probe_state`); ``mo_energies_eh`` the orbital window's energies
    at each node (node x orbital, the window around that geometry's own HOMO;
    an energy not finite ``None``); ``scf_energies_eh`` each node's SCF energy;
    ``orbital_match`` each window orbital's equilibrium partner
    (`spectra.pyscf_vibration.orbital_match`, ``None`` outside the window); a
    node whose SCF failed (did not converge, or stopped) ``None`` in all three;
    ``homo_index_in_window`` the HOMO's place in the window; ``scf_conv_tol``
    and ``scf_conv_tol_grad`` the solver's tolerances, read back.  The nodes,
    the weights, the average, the shift and the marks are derived from these by
    the one derivation (`spectra.derived`, `vibration.probe_derivations`):
    written beside them, checked on read, and not held here.  Populated only
    for a mode the probe ran on."""

    state:                Dict[str, Any]
    mo_energies_eh:       List[Optional[List[Optional[float]]]]
    scf_energies_eh:      List[Optional[float]]
    orbital_match:        List[Optional[List[Optional[int]]]]
    homo_index_in_window: int
    scf_conv_tol:         float
    scf_conv_tol_grad:    float

    __eq__ = _no_equality

    def __post_init__(self):
        """One SCF energy, one window and one row of matches a node, the
        equilibrium's first and never failed; every window the
        equilibrium's length; a failed node null in all three; the HOMO in
        the window."""
        if not isinstance(self.state, Mapping) or "chain" not in self.state:
            raise ValueError(f"ModeElectronicStructure.state is the probe's "
                             f"state's record; got {self.state!r}")
        self.state = dict(self.state)
        energies = list(self.scf_energies_eh)
        n_nodes = len(energies)
        if n_nodes < 1 or energies[0] is None:
            raise ValueError("ModeElectronicStructure: node 0 is the "
                             "equilibrium's SCF, stated")
        first = _node_row(self.mo_energies_eh[0] if self.mo_energies_eh
                          else None, "mo_energies_eh", None)
        if first is None:
            raise ValueError("ModeElectronicStructure: node 0's window is "
                             "the equilibrium's, stated")
        window = len(first)
        if (len(self.mo_energies_eh) != n_nodes
                or len(self.orbital_match) != n_nodes):
            raise ValueError(
                f"ModeElectronicStructure: one window and one row of matches "
                f"a node -- {n_nodes} SCF energies, "
                f"{len(self.mo_energies_eh)} windows, "
                f"{len(self.orbital_match)} rows of matches")
        self.scf_energies_eh = [None if e is None else float(e)
                                for e in energies]
        self.mo_energies_eh = [
            None if row is None else [None if x is None else float(x)
                                      for x in row]
            for row in (_node_row(r, "mo_energies_eh", window)
                        for r in self.mo_energies_eh)]
        self.orbital_match = [
            None if row is None else [None if x is None else int(x)
                                      for x in row]
            for row in (_node_row(r, "orbital_match", window)
                        for r in self.orbital_match)]
        for j in range(n_nodes):
            failed = (self.scf_energies_eh[j] is None,
                      self.mo_energies_eh[j] is None,
                      self.orbital_match[j] is None)
            if len(set(failed)) != 1:
                raise ValueError(
                    f"ModeElectronicStructure: node {j + 1} of {n_nodes} is "
                    f"failed in one of its rows and not the others -- a "
                    f"failed node's SCF energy, window and matches are all "
                    f"null")
        if not 0 <= int(self.homo_index_in_window) < window:
            raise ValueError(
                f"ModeElectronicStructure.homo_index_in_window="
                f"{self.homo_index_in_window} out of range [0, {window})")
        self.homo_index_in_window = int(self.homo_index_in_window)
        self.scf_conv_tol = float(self.scf_conv_tol)
        self.scf_conv_tol_grad = float(self.scf_conv_tol_grad)

    @property
    def window_size(self) -> int:
        """How many orbitals the window holds."""
        return len(self.mo_energies_eh[0])

    def to_dict(self) -> Dict[str, Any]:
        """The block as the file states it but its derived values, which the
        one derivation states beside them (`spectra.derived`).  An orbital
        energy not finite -- a displaced window shorter than the
        equilibrium's, padded by the script -- written null
        (`engines/vibration.md` § 6.4)."""
        return {
            "state":                dict(self.state),
            "mo_energies_eh":       [None if row is None
                                     else finite_or_none(row)
                                     for row in self.mo_energies_eh],
            "scf_energies_eh":      list(self.scf_energies_eh),
            "orbital_match":        [None if row is None else list(row)
                                     for row in self.orbital_match],
            "homo_index_in_window": int(self.homo_index_in_window),
            "scf_conv_tol":         float(self.scf_conv_tol),
            "scf_conv_tol_grad":    float(self.scf_conv_tol_grad),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModeElectronicStructure":
        """Inverse of :meth:`to_dict`; the derived keys a file states beside
        them (checked by the reader, `derived.disagreements`) are not held.
        Its keys are checked by the result's reader, naming the file and
        the mode (:meth:`SpectraResults.from_dict`)."""
        return cls(
            state                = d["state"],
            mo_energies_eh       = d["mo_energies_eh"],
            scf_energies_eh      = d["scf_energies_eh"],
            orbital_match        = d["orbital_match"],
            homo_index_in_window = int(d["homo_index_in_window"]),
            scf_conv_tol         = float(d["scf_conv_tol"]),
            scf_conv_tol_grad    = float(d["scf_conv_tol_grad"]),
        )


# --------------------------------------------------------------------- #
#  One vibrational mode                                                 #
# --------------------------------------------------------------------- #


@dataclass(eq=False)
class ModeData:
    """One vibrational mode.

    Each eigenvector is restricted to the *free* atoms (frozen atoms
    don't move), shape ``(n_free, 3)``; the global
    :attr:`SpectraResults.free_atom_idxs` maps free-atom rows back
    to global atom indices.

    Two normalisations of the same physical mode are provided so
    consumers can pick the one their downstream task requires; they
    differ only by a per-mode scaling factor and are interchangeable
    for direction-of-motion purposes.  See the field docs below.

    Imaginary modes are reported with a negative frequency and
    :attr:`has_imag` ``= True``.  Sign convention follows
    ``ω = sign(λ) * sqrt(|λ|)`` where λ is the mass-weighted Hessian
    eigenvalue, so a saddle's "imaginary" mode becomes a negative
    real number for plotting purposes.

    The optional :attr:`electronic_structure` is populated only for
    modes the probe's selection picked (``es_mode_selection``,
    `engines/vibration.md` § 4.8); every other mode's is ``None``.

    ``ir_intensity_km_mol`` is ``None`` when IR was not requested, and a
    number (0.00 included -- a mode can be genuinely IR-inactive) when it
    was.  How that number was obtained is recorded once for the run in
    :attr:`SpectraResults.ir_route`, not per mode, because one route
    produces the whole tensor.
    """

    index_1based:         int
    frequency_cm1:        float

    # Activities / intensities are optional because either channel may
    # simply not have been asked for -- `compute_raman` off for a
    # frequencies-only run, `compute_ir` off for a Raman-only one.  None
    # is "not computed" and is NEVER the same statement as 0.0, which is
    # a measured absence; `spectra.activity` keeps the two apart and the
    # viewer colours them differently.
    raman_activity_a4_amu: Optional[float]
    ir_intensity_km_mol:   Optional[float]

    # Cartesian normal mode in the canonical mass-weighted convention:
    #     Σ_k m_k |L_k|² = 1     (m_k in amu, `equilibrium.masses_amu`)
    # Use for any physics that depends on the actual amplitude of
    # nuclear motion -- Raman activity (Placzek 45a²+7γ² lands in
    # Å⁴/amu directly), IR intensity, electron-phonon coupling
    # gradients, normal-mode-analysis projections.
    eigenvector_canonical: np.ndarray

    # Same mode, rescaled per mode so its largest absolute Cartesian
    # component is 1 (`normal_modes.display_form`).  Dimensionless.
    # For 3D animation alone: each mode reaches the same peak amplitude on
    # screen regardless of mass distribution.  DO NOT feed this into
    # physical-amplitude formulas -- the units are wrong by a per-mode
    # factor.
    eigenvector_display:   np.ndarray

    # WHETHER THE MODE IS IMAGINARY -- derived, its frequency's sign by the
    # one rule (`vibration.is_imaginary`, `engines/vibration.md` § 6.3):
    # written by both engines and checked on read with the other derived
    # values (`derived.disagreements`).
    has_imag:              bool

    electronic_structure:  Optional[ModeElectronicStructure] = None

    # THE DIPOLE CHANGE ALONG THE MODE, whole: dmu/dQ, x, y, z in
    # D/(Å·amu½), as the engine projected it -- the vector
    # ``ir_intensity_km_mol`` is the orientation average of, and every light
    # direction's strength is computed from (engines/vibration.md § 4.6).
    # ``None`` where the engine kept none (SIESTA, whose infrared is its
    # charges'; PySCF where no infrared was asked).
    dipole_derivative_d_per_ang_amu12: Optional[Tuple[float, float, float]] = None
    # THE POLARIZABILITY CHANGE ALONG THE MODE, whole: dalpha/dQ, the 3x3
    # tensor in Å²/amu½ (Å³ per amu½·Å), as the engine projected it
    # -- the tensor ``raman_activity_a4_amu`` is Placzek's invariant of, and
    # every polarized Raman number, a degenerate set's combinations among
    # them, is computed from (engines/vibration.md § 4.6, § 6.3).  ``None``
    # where the engine kept none (SIESTA, whose Raman is its optical calls';
    # PySCF where no Raman was asked).
    polarizability_derivative_ang2_per_amu12: Optional[List[List[float]]] = None

    __eq__ = _no_equality

    def __post_init__(self):
        """Validate the eigenvector shapes.

        Both eigenvector arrays must be 2-D with the last axis = 3
        (Cartesian x/y/z per free atom) and the same first-axis
        length (cross-mode consistency -- same n_free across all
        modes in a SpectraResults -- is checked at the result level,
        not here).
        """
        self.eigenvector_canonical = _reject_complex_then_asarray(
            self.eigenvector_canonical,
            field="ModeData.eigenvector_canonical")
        self.eigenvector_display = _reject_complex_then_asarray(
            self.eigenvector_display,
            field="ModeData.eigenvector_display")
        for name, arr in (("canonical", self.eigenvector_canonical),
                          ("display",   self.eigenvector_display)):
            if arr.ndim != 2 or arr.shape[1] != 3:
                raise ValueError(
                    f"ModeData.eigenvector_{name} must have shape "
                    f"(n_free, 3); got {arr.shape}"
                )
        if self.eigenvector_canonical.shape != self.eigenvector_display.shape:
            raise ValueError(
                f"ModeData: eigenvector_canonical and eigenvector_display "
                f"must have the same shape; got "
                f"{self.eigenvector_canonical.shape} vs "
                f"{self.eigenvector_display.shape}"
            )
        if self.dipole_derivative_d_per_ang_amu12 is not None:
            v = np.asarray(self.dipole_derivative_d_per_ang_amu12, dtype=float)
            if v.shape != (3,) or not np.all(np.isfinite(v)):
                raise ValueError(
                    f"ModeData.dipole_derivative_d_per_ang_amu12 is three "
                    f"finite numbers, x, y, z; got "
                    f"{self.dipole_derivative_d_per_ang_amu12!r}")
            self.dipole_derivative_d_per_ang_amu12 = tuple(float(x) for x in v)
        if self.polarizability_derivative_ang2_per_amu12 is not None:
            t = np.asarray(self.polarizability_derivative_ang2_per_amu12,
                           dtype=float)
            if t.shape != (3, 3) or not np.all(np.isfinite(t)):
                raise ValueError(
                    f"ModeData.polarizability_derivative_ang2_per_amu12 is a "
                    f"3x3 tensor of finite numbers; got "
                    f"{self.polarizability_derivative_ang2_per_amu12!r}")
            self.polarizability_derivative_ang2_per_amu12 = t.tolist()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index_1based":          int(self.index_1based),
            "frequency_cm1":         float(self.frequency_cm1),
            "raman_activity_a4_amu": (None if self.raman_activity_a4_amu is None
                                      else float(self.raman_activity_a4_amu)),
            "ir_intensity_km_mol":   (None if self.ir_intensity_km_mol is None
                                      else float(self.ir_intensity_km_mol)),
            "eigenvector_canonical": self.eigenvector_canonical.tolist(),
            "eigenvector_display":   self.eigenvector_display.tolist(),
            "has_imag":              bool(self.has_imag),
            "electronic_structure":  (None if self.electronic_structure is None
                                      else self.electronic_structure.to_dict()),
            "dipole_derivative_d_per_ang_amu12": (
                None if self.dipole_derivative_d_per_ang_amu12 is None
                else list(self.dipole_derivative_d_per_ang_amu12)),
            "polarizability_derivative_ang2_per_amu12": (
                None if self.polarizability_derivative_ang2_per_amu12 is None
                else [list(r) for r in
                      self.polarizability_derivative_ang2_per_amu12]),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModeData":
        # ITS KEYS checked by the result's reader, naming the file and the
        # mode (:meth:`SpectraResults.from_dict`).
        es = d["electronic_structure"]
        return cls(
            index_1based          = int(d["index_1based"]),
            frequency_cm1         = float(d["frequency_cm1"]),
            raman_activity_a4_amu = (None if d["raman_activity_a4_amu"] is None
                                     else float(d["raman_activity_a4_amu"])),
            ir_intensity_km_mol   = (None if d["ir_intensity_km_mol"] is None
                                     else float(d["ir_intensity_km_mol"])),
            eigenvector_canonical = np.asarray(d["eigenvector_canonical"],
                                               dtype=float),
            eigenvector_display   = np.asarray(d["eigenvector_display"],
                                               dtype=float),
            has_imag              = bool(d["has_imag"]),
            electronic_structure  = (None if es is None
                                     else ModeElectronicStructure.from_dict(es)),
            # MEASURED, empty where a result before version 12 states none
            # (:data:`FAMILY`).
            dipole_derivative_d_per_ang_amu12 = d.get(
                "dipole_derivative_d_per_ang_amu12"),
            # MEASURED, empty where a result before version 19 states none
            # (:data:`FAMILY`).
            polarizability_derivative_ang2_per_amu12 = d.get(
                "polarizability_derivative_ang2_per_amu12"),
        )


# --------------------------------------------------------------------- #
#  The modes' temperatures a result states                              #
# --------------------------------------------------------------------- #


def _stated_mode_temperatures(d: Mapping[str, Any]) -> Optional[List[float]]:
    """The modes' temperatures a result file states (`derived.
    stated_temperatures`, as `normal_modes.mode_temperatures` takes them)
    -- ``None`` where it states none."""
    stated = stated_temperatures(d.get(THERMAL_KEY))
    return None if stated is None else mode_temperatures(None, stated)


# --------------------------------------------------------------------- #
#  Complete results from a Spectra run                                  #
# --------------------------------------------------------------------- #


def equilibrium_block(scf_energy_eh, mo_energies_eh, homo_idx,
                      masses_amu=None,
                      polarizability_ang3=None) -> Dict[str, Any]:
    """The result's equilibrium block (`engines/vibration.md` § 6.2): its
    energy subgroup, which travels whole or not at all, the masses the
    modes are weighted by, beside the structure, and the static
    polarizability at the run's geometry -- PySCF's, where its Raman ran
    (§ 4.6), a 3x3 tensor in Å³ -- each stated where it is known."""
    return {"scf_energy_eh": scf_energy_eh, "mo_energies_eh": mo_energies_eh,
            "homo_idx": homo_idx,
            **({"masses_amu": masses_amu} if masses_amu is not None else {}),
            **({"polarizability_ang3": polarizability_ang3}
               if polarizability_ang3 is not None else {})}


def relaxation_block(*, enabled, already_relaxed, n_steps=0, record=None,
                     max_force_eh_bohr=None, max_force_all_atoms_eh_bohr=None,
                     converged=None, warning=None) -> Dict[str, Any]:
    """The result's relaxation block (`engines/vibration.md` § 6.2) -- ONE
    shape, both engines' writers': every key stated from the first write,
    ``None`` where not yet known, ``record`` the record of the call that
    relaxed, whole, where one did -- SIESTA's `relax` call of the run, read
    from its index (`engines/vibration-siesta-run.md` § 3) -- else ``None``:
    PySCF relaxes inside its one deck."""
    return {"enabled": bool(enabled), "already_relaxed": bool(already_relaxed),
            "n_steps": int(n_steps), "record": record,
            "max_force_eh_bohr": max_force_eh_bohr,
            "max_force_all_atoms_eh_bohr": max_force_all_atoms_eh_bohr,
            "converged": converged, "warning": warning}


class JudgedForce(NamedTuple):
    """THE FORCES AT A VIBRATION'S GEOMETRY, judged (:func:`judged_force`):
    ``largest_free`` the largest absolute Cartesian component over the free
    atoms, the number judged; ``largest_all`` the same over every atom,
    recorded beside it; ``converged`` the verdict against the criterion --
    ``None`` with no criterion, and all three ``None`` with no forces."""
    largest_free: Optional[float]
    largest_all: Optional[float]
    converged: Optional[bool]


def judged_force(forces, n_atoms: int, free_atom_idxs: Sequence[int],
                 criterion: Optional[float] = None) -> JudgedForce:
    """THE ONE RULE A VIBRATION'S GEOMETRY IS JUDGED BY (R5,
    `science/normal-modes.md` § 6: stationarity is judged in the subspace
    that is diagonalised; `engines/vibration.md` § 4.3, § 5.5): the largest
    absolute Cartesian component -- the engines' own convention, which a
    relaxation record's steps are read by too (`parse.contract.force_figures`,
    `model/parse.md` § 5b.1; `engines/vibration.md` § 4.5 says why the two
    spell it apart) -- of ``forces``, one row of three per atom,
    ``n_atoms`` rows, in one unit, a gradient as well as a force -- over the
    free atoms ``free_atom_idxs``, and over every atom, never judged: a held
    atom keeps the force that holds it; with ``criterion``, in the same
    unit, whether the free atoms' is within it.  ``forces`` ``None`` -- none
    read -- judges nothing.  A table that is not ``n_atoms`` rows of three is
    refused (:class:`ValueError`).  Asked by the SIESTA run's analysis
    (`vibrational_analysis`, its reference step's forces in eV/Å) and by the
    PySCF script, imported from ``mb_pyscf.pyz`` (its relaxation's steps and
    verdict, and its gradient check, in Eh/Bohr)."""
    if forces is None:
        return JudgedForce(None, None, None)
    table = np.abs(np.asarray(forces, dtype=float))
    if table.shape != (int(n_atoms), 3):
        raise ValueError(
            f"the forces describe "
            f"{table.shape[0] if table.ndim else '?'} atoms; the structure "
            f"has {int(n_atoms)}")
    largest_free = float(table[[int(i) for i in free_atom_idxs]].max())
    return JudgedForce(
        largest_free, float(table.max()),
        None if criterion is None else bool(largest_free <= float(criterion)))


def hessian_scope_of(held: Sequence[int]) -> str:
    """WHAT A VIBRATION'S HESSIAN COVERS (`engines/vibration.md` § 4.4,
    § 6.2) -- the one decider the SIESTA run's analysis
    (`vibrational_analysis`), the PySCF script, imported from
    ``mb_pyscf.pyz``, and the reader's check ask: ``"free"``, second
    derivatives for the free atoms alone, where any atom is ``held``;
    ``"all"``, every atom, where none is."""
    return "free" if len(list(held)) else "all"


def every_atom_held_words(n_atoms: int) -> str:
    """WHY A VIBRATION HOLDING EVERY ATOM IS REFUSED -- the one sentence
    (`engines/vibration.md` § 3.3, § 5.8): nothing moves, so no mode would
    be reported.  Said by prep's one check, both engines'
    (`validation.spectra`), and by the SIESTA run's analysis's own guard
    beside the
    job (`vibrational_analysis`), where that check does not travel."""
    return (f"every atom is held: a vibration needs at least one free atom "
            f"-- with all {int(n_atoms)} held, nothing moves and no mode "
            f"would be reported.")


#: WHAT A GEOMETRY OFF ITS STATIONARY POINT MEANS FOR THE MODES -- the one
#: sentence :func:`not_stationary_words` says it in, every route's warning of
#: a judged force above its criterion (`engines/vibration.md` § 4.3,
#: § 5.5).
NOT_STATIONARY_CONSEQUENCE = ("the frequencies are the curvature at this "
                              "point, not at the minimum, and will be off")


def not_stationary_words(largest: str, criterion: str) -> str:
    """THE WARNING A GEOMETRY ABOVE ITS CRITERION CARRIES, both routes' --
    the SIESTA run's analysis's (`vibrational_analysis`) and the PySCF script's
    gradient check, imported from ``mb_pyscf.pyz`` (`engines/vibration.md`
    § 4.3, § 5.5): the largest force on the free atoms (:func:`judged_force`)
    and the criterion it is above, each in its route's own unit and words
    (``largest``, ``criterion``), then what that means
    (:data:`NOT_STATIONARY_CONSEQUENCE`).  The route adds its remedy
    (`vibrational_analysis.nonstationary_remedy`) after it."""
    return (f"the geometry the frequencies are taken at is not a stationary "
            f"point at this level of theory: the largest force on the free "
            f"atoms is {largest} against {criterion}.  "
            f"{NOT_STATIONARY_CONSEQUENCE[:1].upper()}"
            f"{NOT_STATIONARY_CONSEQUENCE[1:]}.")


def computed_on(engine: str, structure) -> Tuple[Tuple[str, str, str],
                                                  Optional[np.ndarray]]:
    """THE AXES ``engine`` COMPUTED ``structure`` ON, and its box where one
    of them is not isolated -- what the one harmonic path is handed beside
    the block (`normal_modes.rigid_motions`): the axes `cell`'s one door
    answers (`cell.engine_axis_kinds`: a cluster's for an engine in free
    space), the box the structure's (`Structure.resolve_cell`).  On the host
    alone, never a job's: the reader's (`engines/vibration.md` § 6.6), and
    the count `prep` states before the run (`validation.spectra.modes_of`),
    so the two count on one answer."""
    from ..cell import computes_a_molecule, engine_axis_kinds
    kinds = tuple(str(k) for k in engine_axis_kinds(engine, structure))
    if computes_a_molecule(engine, structure):
        return kinds, None  # type: ignore[return-value]
    return kinds, np.asarray(structure.resolve_cell(), dtype=float)  # type: ignore[return-value]


@dataclass(frozen=True, eq=False)
class ResultModes:
    """A RESULT'S MODES, as :func:`result_modes` assembles them for both
    routes (`engines/vibration.md` § 4.5, which says which route stores each
    field and which reads it): ``modes``, one :class:`ModeData` per mode,
    ascending; ``removed_motions``, ``{count, patterns}``;
    ``hessian_eh_per_bohr2``, the force constants ``(n_free, 3, n_free, 3)``;
    ``free_atom_idxs``, the free atoms' user indices, ascending, which the
    rows of all three follow; ``eigenvalues``, the mass-weighted Hessian's,
    Eh/(Bohr^2 amu), whose signed square roots are the signed omega
    (`normal_modes.signed_omega`, § 4.1); ``eigenvectors_canonical``, the
    modes' canonical rows as one array ``(n_modes, n_free, 3)``, the rows a
    derivative is projected onto (§ 4.6); ``degenerate_sets``, the modes of
    one frequency by the structure's symmetry, as the result states them
    (`normal_modes.degenerate_set_rows`, § 4.5)."""
    modes: List[ModeData]
    removed_motions: Dict[str, Any]
    hessian_eh_per_bohr2: np.ndarray
    free_atom_idxs: List[int]
    eigenvalues: np.ndarray
    eigenvectors_canonical: np.ndarray
    degenerate_sets: List[Dict[str, Any]]


def result_modes(hessian, masses_amu, positions_ang, held, axis_kind,
                 cell=None, permutation: Optional[Permutation] = None, *,
                 species) -> ResultModes:
    """THE ONE ASSEMBLY OF A RESULT'S MODES (`engines/vibration.md` § 4.5),
    which both routes call: the PySCF script's Phase 2, imported from
    ``mb_pyscf.pyz``, and the SIESTA run's analysis
    (`spectra.vibrational_analysis`), each storing what
    :class:`ResultModes` says that route stores of it.

    The one harmonic path, `normal_modes.vibrational_modes`, on ``hessian``
    -- the second-derivative table ``(n, n, 3, 3)`` in Eh/Bohr^2, filled at
    least over the free atoms -- at ``masses_amu``, ``positions_ang``, the
    ``held`` atoms (0-based), ``axis_kind`` and ``cell``, and ``species``
    (each atom's label as the engine is handed it), every per-atom input in
    the block's order.  Then the steps after it, each from its one
    home: each mode's sign by the one rule, in the user order
    (`normal_modes.signs_fixed`), its wavenumber
    (`normal_modes.frequencies_cm1`), its imaginary flag
    (`vibration.is_imaginary`), its display form
    (`normal_modes.display_form`) and its record, :class:`ModeData`, with no
    strength and no probe; the removed motions, their count and patterns
    over the free atoms; the force constants as the result states them, the
    free block (`normal_modes.free_block`, § 6.2); and the modes of one
    frequency, by the structure's symmetry (`normal_modes.degenerate_sets`,
    § 4.5), read in the block's own order -- which modes an operation mixes
    does not depend on the order the atoms are listed in.

    ``permutation`` is the order record of a sorted copy the block was
    computed in -- SIESTA's held-first deck (§ 5.2): every row then goes back
    to the user order through its one inversion
    (`atom_permutation.map_rows_to_user_order`, `engines/vibration.md` I7)
    -- the modes', the
    patterns' and both atom axes of the force constants -- and
    ``free_atom_idxs`` are user indices.  With none, the block's order is
    the user order (`model/atom-index.md` § 4.2, I2)."""
    n = len(masses_amu)
    held_rows = sorted({int(i) for i in held})
    eigenvalues, canonical_rows, pattern_rows = vibrational_modes(
        hessian, masses_amu, positions_ang, held_rows, tuple(axis_kind),
        cell=cell)
    free_rows = free_atoms(n, held_rows)
    sets = degenerate_sets(canonical_rows, masses_amu, positions_ang,
                           held_rows, tuple(axis_kind), cell=cell,
                           species=species)
    canonical, free_atom_idxs = map_rows_to_user_order(
        permutation, canonical_rows, free_rows, n)
    # EACH MODE'S SIGN BY THE ONE RULE, taken in the user order so one
    # block states one sign in whichever order it was computed (§ 4.5).
    canonical = signs_fixed(canonical)
    patterns, _ = map_rows_to_user_order(permutation, pattern_rows,
                                         free_rows, n)
    display = display_form(canonical)
    frequencies = frequencies_cm1(eigenvalues)
    modes = [ModeData(index_1based=k + 1, frequency_cm1=float(f),
                      raman_activity_a4_amu=None, ir_intensity_km_mol=None,
                      eigenvector_canonical=canonical[k],
                      eigenvector_display=display[k],
                      has_imag=is_imaginary(f))
             for k, f in enumerate(frequencies)]
    removed = [np.asarray(p, dtype=float).tolist() for p in patterns]
    return ResultModes(
        modes=modes,
        removed_motions={"count": len(removed), "patterns": removed},
        # BOTH ATOM AXES in the free atoms' user order: the block's own rows
        # of them, put in it through the same inversion.
        hessian_eh_per_bohr2=free_block(hessian, map_rows_to_user_order(
            permutation, free_rows, free_rows, n)[0]),
        free_atom_idxs=free_atom_idxs,
        eigenvalues=eigenvalues,
        eigenvectors_canonical=canonical,
        degenerate_sets=degenerate_set_rows(sets, frequencies))


@dataclass(eq=False)
class SpectraResults:
    """Engine-agnostic result of a Spectra run.

    Each ``phase_*`` states what the result holds of its phase --
    *complete*, *empty* or *not requested*; whether a phase is underway is
    its run's, never the file's (`engines/vibration.md` § 4.9).  A mode
    with ``electronic_structure = None`` is one the probe's selection left
    out, or one it has not reached; ``selected_mode_idxs_1based`` names
    the modes the probe selected.

    ``structure`` states the geometry the result was taken from, whole
    (`engines/vibration.md` § 6.10); ``engine`` +
    ``engine_version`` + ``molbuilder_version`` give the software
    stack used; ``timestamp`` is ISO-8601 UTC.
    """

    # Provenance
    schema_version:       int
    engine:               str
    engine_version:       str
    molbuilder_version:   str
    timestamp:            str                    # ISO-8601 UTC

    n_atoms_total:        int
    free_atom_idxs:       List[int]              # 0-based, complement of frozen
    frozen_atom_idxs:      List[int]              # 0-based

    # Reference SCF + MO spectrum at the input (un-displaced) geometry.
    # OPTIONAL as a block (`web/spectra.md` § 9b.3): a molecular-orbital
    # spectrum is PySCF's; SIESTA's force-constant route has a total energy
    # it does not report here and no HOMO to name.  ``None`` is "this engine
    # has none", never a fabricated orbital 0.  The three travel together.
    equilibrium_scf_eh:        Optional[float]
    equilibrium_mo_energies_eh: Optional[np.ndarray]  # ALL MOs (not the window subset)
    equilibrium_homo_idx:      Optional[int]      # index into the array above

    modes:                     List[ModeData]    # sorted by frequency ascending

    # Which modes were selected for ES treatment (1-based indices).
    # When live-watching, modes in this list may have
    # electronic_structure = None until their SCFs complete.
    selected_mode_idxs_1based: List[int]

    # The originating config as JSON-safe dict (provenance + replay).
    config:                    Dict[str, Any]

    # Methods-section prose + bibliography keys actually cited.
    # Populated as layers complete (grows as the run progresses);
    # may be empty strings / lists during early phases.
    methods_text:              str
    bibliography_keys:         List[str]

    #: How dmu/dR was obtained, for the run as a whole:
    #:   "analytic"          -- pyscf.prop.infrared, off the Hessian's own
    #:                          CPHF solution, no extra SCFs;
    #:   "finite-difference" -- the 6N-SCF dipole sweep, either because
    #:                          Raman's displacement loop was running
    #:                          anyway (so the dipole read was free) or
    #:                          because the analytic module is absent;
    #:   "charges"           -- SIESTA: the force-constant run's partial
    #:                          charges, stored; the infrared derived from
    #:                          them on request (`spectra.infrared`);
    #:   "none"              -- no route has produced it: not requested, or
    #:                          on PySCF, before its Hessian.
    ir_route:                  str = ROUTE_NONE
    #: The finite-difference step actually used for dmu/dR, in Angstrom,
    #: when (and only when) that route ran.  Carried because a Methods
    #: section quoting a finite-difference derivative has to state its
    #: step to be reproducible; ``None`` on the analytic route, which
    #: has no step to state.
    ir_fd_step_ang:            Optional[float] = None
    #: How dalpha/dR was obtained, for the run as a whole (engines/vibration.md § 4.6):
    #:   "finite-difference" -- PySCF: central differences of the analytic
    #:                          CPHF polarizability over the free Cartesians;
    #:   "optical"           -- SIESTA: its optical calls' eps2 at +dQ and
    #:                          -dQ along each mode computed, the strength
    #:                          derived on request at a laser
    #:                          (`spectra.raman`);
    #:   "none"              -- Raman was not requested, the engine computes
    #:                          no intensities, on PySCF before its sweep
    #:                          has ended, or on SIESTA no mode was on --
    #:                          every optical call left out, the phase
    #:                          complete (`engines/vibration-raman.md`
    #:                          § 3).
    raman_route:               str = ROUTE_NONE
    #: The step of that difference, in Angstrom, when the route ran.
    raman_fd_step_ang:         Optional[float] = None
    # WHAT THE RESULT HOLDS OF EACH PHASE -- the writers write
    # :data:`PHASE_EMPTY`, :data:`PHASE_COMPLETE` or
    # :data:`PHASE_NOT_REQUESTED`, which is terminal (`engines/vibration.md`
    # § 4.9); a reader asks complete and not requested alone and takes any
    # other word as not held, refusing none -- so a file an older molbuilder
    # wrote, ``running`` among its words, reads by the same rule.
    phase_frequencies:         str = PHASE_EMPTY
    phase_raman:               str = PHASE_EMPTY
    #: The infrared intensities' own flag (`engines/vibration.md` § 4.9):
    #: closed with the Raman sweep that carries the dipole, or by the
    #: dipole sweep alone; on SIESTA, complete once the run's charges are
    #: stored.
    phase_ir:                  str = PHASE_EMPTY
    phase_es:                  str = PHASE_EMPTY
    #: The relaxation is a tracked phase (`engines/vibration.md` § 4.9): the
    #: viewer tracks every phase, and a silent gap while geomeTRIC works
    #: would read as a stalled run.  `not requested` from the first write
    #: under already_relaxed, the gradient check's number in `relaxation`
    #: beside it.
    phase_relaxation:          str = PHASE_EMPTY
    #: The relaxation's progress and result, the one shape both writers
    #: write (:func:`relaxation_block`) -- written live, so the page shows
    #: its step and largest force ticking down.
    relaxation:                Dict[str, Any] = field(default_factory=dict)
    #: The thermochemistry -- headline numbers at
    #: temperature_K (and pressure_atm for "rrho"; null for
    #: "vibrational-only", which no pressure enters), the T-grid arrays the
    #: viewer's curves draw, and `regime`: "rrho" for a free molecule,
    #: "vibrational-only" (stated, never refused) when atoms are held: there
    #: is no gas-phase partition function to add, and the whole-body motions
    #: that survived the hold were removed before diagonalising
    #: (`removed_motions`).  The headline and every grid point are ONE sum,
    #: and the headline temperature is on the grid (engines/vibration.md § 4.7).
    thermo:                    Dict[str, Any] = field(default_factory=dict)
    #: What the harmonic analysis removed before diagonalising --
    #: {count, patterns: (count, n_free, 3) Cartesian, orthonormal over the
    #: free atoms}.  Every mode in `modes` is a vibration BECAUSE these were
    #: taken out first (science/normal-modes.md R3-R4); a reader that wants
    #: to see the difference between 3 N_free and len(modes) finds it here.
    #: Empty before the harmonic analysis has run (§ 6.5).
    removed_motions:           Dict[str, Any] = field(default_factory=dict)
    #: The modes of one frequency, by the structure's symmetry
    #: (`engines/vibration.md` § 4.5): one row per set, ``{modes,
    #: frequency_cm1, spread_cm1}`` (`normal_modes.degenerate_set_rows`) --
    #: the one assembly's, checked on read against the stored modes (§ 6.6);
    #: empty where the structure has none, and before the modes exist.
    degenerate_sets:           List[Dict[str, Any]] = field(default_factory=list)
    #: What the Hessian covered -- "free" (second derivatives for the free
    #: atoms only; atoms are held) or "all" (every atom; nothing held), the
    #: one decider's word (:func:`hessian_scope_of`) -- and how many atoms
    #: that was.  A reader comparing two runs' costs
    #: or Methods paragraphs needs it stated, not inferred from the frozen
    #: list.  "" before the Hessian is computed (§ 6.5).
    hessian_scope:             str = ""
    n_atoms_in_hessian:        Optional[int] = None
    #: Whether the Hessian itself was density fitted.  The SCF may be
    #: while the Hessian is not (the free-atom route), and a Methods
    #: paragraph has to say which.  None before the Hessian, and on SIESTA.
    hessian_density_fit:       Optional[bool] = None

    # Equilibrium geometry -- element symbols + Cartesian positions in Å:
    # the structure's, filled from it (``__post_init__``); handed in beside
    # the structure by the writer that builds the result in memory
    # (`spectra.vibrational_analysis`), and checked against it.  ``None``
    # before any geometry exists; never a key of the file (§ 6.10, part 2).
    equilibrium_elements:      Optional[List[str]]  = None
    equilibrium_positions_ang: Optional[np.ndarray] = None
    #: Every atom's mass in amu, in the user order -- the masses the
    #: analysis weighted by, as the deck stated them (`engines/vibration.md`
    #: § 6.2, I3).  Travels with the geometry: stated wherever the geometry
    #: is, and refused without it.
    equilibrium_masses_amu:    Optional[np.ndarray] = None
    #: The static polarizability tensor at the run's geometry, Å³ --
    #: PySCF's, where its Raman ran (`engines/vibration.md` § 4.6); ``None``
    #: before its sweep, on SIESTA and with Raman off.
    equilibrium_polarizability_ang3: Optional[np.ndarray] = None

    # THE ENGINE'S OWN FACTS (`engines/vibration.md` § 6.2): `{}` on PySCF;
    # on SIESTA the force-constant file, its step and range, the block's
    # asymmetry and the criterion the reference geometry was judged by.
    engine_metadata:           Dict[str, Any] = field(default_factory=dict)

    # Runtime facts captured by the emitted script when it ran.  The
    # canonical key list is molbuilder.runtime_info.RUNTIME_INFO_KEYS --
    # NOT restated here: a list repeated in prose is a list that drifts.
    # Engines may also record keys beyond the canonical set (the PySCF
    # script adds scf_conv_tol, scf_solver_class, ...), so treat this as
    # an open dict whose canonical members are documented there.  Lets the
    # /results page display "this run used 20 PySCF threads, BLAS=1,
    # GPU ON (RTX 4090, CC 8.9, CUDA 12.4)" so users can verify
    # the resources actually matched what they expected -- a 40-on-
    # 20-cores oversubscription leaves a clear trail.  PySCF's: a SIESTA
    # result states none, and the UI no-ops on missing keys.
    runtime_info:              Dict[str, Any] = field(default_factory=dict)

    #: THE STRUCTURE, WHOLE -- `Structure.to_dict(view=False)` of the
    #: equilibrium structure (engines/vibration.md § 6.10): the geometry the Hessian is
    #: taken at, its box, its labels, the held atoms as its two held labels.
    #: ``None`` only while a PySCF run has no geometry yet.
    structure:                 Optional[Dict[str, Any]] = None

    #: THE ATOM INDEX MAP (model/atom-index.md § 5) -- the result is listed by
    #: user index, and each atom's engine index is its stages' deck order (held
    #: atoms first for SIESTA's; PySCF's the user order).  Every writer states
    #: it, from the run's first write; a result without one is refused
    #: (:meth:`atom_index_map_stated`).
    atom_index_map:            Optional[Dict[str, Any]] = None

    #: THE FORCE-CONSTANT RUN'S CHARGES (engines/vibration.md § 5.10
    #: ②) -- :func:`checked_partial_charges`'s shape; ``None`` on PySCF and
    #: from a deck that asked for none.
    partial_charges:           Optional[Dict[str, Any]] = None

    #: THE OPTICAL CALLS' CITATION (engines/vibration-siesta-run.md § 8, § 6.2)
    #: -- :func:`checked_optical`'s shape; ``None`` where no optical call was
    #: planned, and on PySCF.
    optical:                   Optional[Dict[str, Any]] = None

    #: THE MODES' TEMPERATURES the file states its ``modes_thermal`` at
    #: (engines/vibration.md § 6.6) -- the file's own list, kept so a file
    #: read and written again states the same block; ``None`` on a result
    #: built in memory, whose list is today's at the record's temperature
    #: (`normal_modes.mode_temperatures`), and on a file before its modes
    #: exist, which states none (§ 6.5).
    mode_temperatures_k:       Optional[List[float]] = None

    #: THE FORCE CONSTANTS (engines/vibration.md § 6.2) -- the free-free
    #: block of the Hessian the route handed the one harmonic path, laid out
    #: ``(n_free, 3, n_free, 3)`` in Eh/bohr^2 over the free atoms in the
    #: free list's order (`normal_modes.free_block`); ``None`` before the
    #: modes exist.
    hessian_eh_per_bohr2:      Optional[np.ndarray] = None

    __eq__ = _no_equality

    def __post_init__(self):
        """Normalise + cross-field shape-validate.

        At the SpectraResults level we can check that:
          * equilibrium_mo_energies_eh is a 1-D float array;
          * homo_idx is in range;
          * free_atom_idxs + frozen_atom_idxs partition [0, n_atoms_total);
          * every mode's two eigenvector arrays (canonical, display)
            have the same n_free (= len(free_atom_idxs));
          * every mode's electronic_structure (when present) has
            the same window size.

        Anything that fails here is a programmer / parser error
        (the dataclass should never have been constructed); raising
        at __post_init__ catches the bug at the construction site
        rather than when the UI hits the inconsistency rendering.
        """
        # Equilibrium block -- present whole, or absent whole.  A null in
        # one slot of a block the other slots fill is a broken file, not an
        # engine that has none: the energy is the reference every displaced
        # SCF is measured against, and a None there fails a hundred lines
        # later inside a subtraction.
        _eq = (self.equilibrium_scf_eh, self.equilibrium_mo_energies_eh,
               self.equilibrium_homo_idx)
        _absent = [v is None for v in _eq]
        if any(_absent) and not all(_absent):
            raise ValueError(
                "SpectraResults: the equilibrium block (scf_energy_eh, "
                "mo_energies_eh, homo_idx) travels whole or not at all; "
                f"absent = {dict(zip(('scf_energy_eh', 'mo_energies_eh', 'homo_idx'), _absent))}")
        if self.equilibrium_mo_energies_eh is not None:
            self.equilibrium_mo_energies_eh = _reject_complex_then_asarray(
                self.equilibrium_mo_energies_eh,
                field="SpectraResults.equilibrium_mo_energies_eh",
            )
            if self.equilibrium_mo_energies_eh.ndim != 1:
                raise ValueError(
                    f"SpectraResults.equilibrium_mo_energies_eh must be 1-D; "
                    f"got shape {self.equilibrium_mo_energies_eh.shape}"
                )
            n_mos = self.equilibrium_mo_energies_eh.size
            if (self.equilibrium_homo_idx is None
                    or not 0 <= self.equilibrium_homo_idx < n_mos):
                raise ValueError(
                    f"SpectraResults.equilibrium_homo_idx="
                    f"{self.equilibrium_homo_idx} out of range [0, {n_mos})"
                )
        # Free + fixed atom partition -- AND ITS ORDER: the free list is the
        # order of every mode's eigenvector rows, ascending (§ 6.10, part 2,
        # "stated and checked"); a file listing them otherwise would animate
        # the wrong atoms with no word.
        free_list = [int(i) for i in self.free_atom_idxs]
        if free_list != sorted(free_list):
            raise ValueError(
                "SpectraResults: free_atom_idxs must be ascending -- the "
                "order of every mode's eigenvector rows")
        free_set   = set(free_list)
        frozen_set = set(int(i) for i in self.frozen_atom_idxs)
        # THE SCOPE AGREES WITH THE HELD SET (§ 6.10, part 2), by the one
        # decider the writers ask (:func:`hessian_scope_of`); "" before the
        # Hessian.
        if self.hessian_scope and (self.hessian_scope
                                   != hessian_scope_of(frozen_set)):
            raise ValueError(
                f"SpectraResults: hessian_scope {self.hessian_scope!r} with "
                + (f"atoms held ({sorted(frozen_set)[:20]}) -- a held atom is "
                   f"outside the Hessian, whose scope is 'free'"
                   if frozen_set else
                   "no atom held -- the Hessian is over every atom, 'all'"))
        if free_set & frozen_set:
            raise ValueError(
                f"SpectraResults: free_atom_idxs and frozen_atom_idxs overlap "
                f"at indices {sorted(free_set & frozen_set)}"
            )
        # True partition: the union must be EXACTLY range(n_atoms_total) --
        # an out-of-range index would silently drop that atom's
        # displacement in the frontend scatter (`web/spectra.md` § 8).
        # Without materialising range(n_atoms_total): a file claiming 1e12
        # atoms must be refused, not answered with a MemoryError.  A set of n distinct indices all inside [0, n) IS
        # range(n); the listing of what is missing stops after twenty.
        n = int(self.n_atoms_total)
        union = free_set | frozen_set
        extra = sorted(i for i in union if not 0 <= i < n)
        if extra or len(union) != n:
            from itertools import islice
            missing = list(islice((i for i in range(max(n, 0))
                                   if i not in union), 20))
            more = "..." if len(union) + len(missing) < n else ""
            raise ValueError(
                f"SpectraResults: free_atom_idxs + frozen_atom_idxs must "
                f"partition range({n})"
                f"; "
                f"missing={missing}{more} out-of-range/extra={extra}"
            )
        for name, val, routes in (("ir_route", self.ir_route, IR_ROUTES),
                                  ("raman_route", self.raman_route,
                                   RAMAN_ROUTES)):
            if val not in routes:
                raise ValueError(
                    f"SpectraResults.{name}={val!r} is not a route; "
                    f"expected one of {routes}")
        # THE STRUCTURE, WHOLE (§ 6.10): stated, it IS the geometry -- the
        # file's own count, held list and coordinates are checked against it
        # (§ 6.6) -- and a geometry is never stated without it: both writers
        # state the structure with the geometry it holds.
        if self.structure is None and self.equilibrium_elements is not None:
            raise ValueError(
                "SpectraResults: the result states its geometry without its "
                "structure -- the structure, whole, is the geometry "
                "(engines/vibration.md 6.10)")
        if self.structure is not None:
            s = _Structure.from_dict(self.structure)
            if s.n_atoms != int(self.n_atoms_total):
                raise ValueError(
                    f"SpectraResults: the structure holds {s.n_atoms} atoms "
                    f"and n_atoms_total says {self.n_atoms_total}")
            held = s.held_atoms(for_spectrum=True)
            if held != sorted(frozen_set):
                raise ValueError(
                    f"SpectraResults: the structure holds {held} by its "
                    f"held labels and the file states {sorted(frozen_set)}")
            pos = np.asarray(s.positions, dtype=float)
            if self.equilibrium_elements is None:
                self.equilibrium_elements = list(s.elements)
                self.equilibrium_positions_ang = pos
            elif (list(self.equilibrium_elements) != list(s.elements)
                  or not np.allclose(self.equilibrium_positions_ang, pos,
                                     rtol=0.0, atol=1e-9)):
                raise ValueError(
                    "SpectraResults: the structure and the equilibrium "
                    "geometry disagree")
        # Equilibrium geometry (optional).  When both elements and
        # positions are supplied, validate shape + count match.
        if self.equilibrium_elements is not None or self.equilibrium_positions_ang is not None:
            if self.equilibrium_elements is None or self.equilibrium_positions_ang is None:
                raise ValueError(
                    "SpectraResults: equilibrium_elements and "
                    "equilibrium_positions_ang must be supplied together "
                    "(both or neither)."
                )
            self.equilibrium_positions_ang = _reject_complex_then_asarray(
                self.equilibrium_positions_ang,
                field="SpectraResults.equilibrium_positions_ang",
            )
            if (self.equilibrium_positions_ang.ndim != 2
                    or self.equilibrium_positions_ang.shape[1] != 3):
                raise ValueError(
                    f"SpectraResults.equilibrium_positions_ang must "
                    f"have shape (n_atoms, 3); got "
                    f"{self.equilibrium_positions_ang.shape}"
                )
            n_geom = self.equilibrium_positions_ang.shape[0]
            if n_geom != len(self.equilibrium_elements):
                raise ValueError(
                    f"SpectraResults: equilibrium_elements has "
                    f"{len(self.equilibrium_elements)} symbols but "
                    f"equilibrium_positions_ang has {n_geom} rows"
                )
            if n_geom != self.n_atoms_total:
                raise ValueError(
                    f"SpectraResults: geometry has {n_geom} atoms but "
                    f"n_atoms_total = {self.n_atoms_total}"
                )
        # THE MASSES TRAVEL WITH THE GEOMETRY (`engines/vibration.md` I3):
        # one positive finite number per atom, stated wherever the geometry
        # is.
        if self.equilibrium_masses_amu is not None:
            if self.equilibrium_positions_ang is None:
                raise ValueError(
                    "SpectraResults: equilibrium masses without the geometry "
                    "they belong to")
            self.equilibrium_masses_amu = _reject_complex_then_asarray(
                self.equilibrium_masses_amu,
                field="SpectraResults.equilibrium_masses_amu")
            m = self.equilibrium_masses_amu
            if m.shape != (int(self.n_atoms_total),) or not (
                    np.isfinite(m).all() and (m > 0).all()):
                raise ValueError(
                    f"SpectraResults: equilibrium masses_amu must be one "
                    f"positive finite number per atom ({self.n_atoms_total}); "
                    f"got {m.tolist()}")
        elif self.equilibrium_positions_ang is not None:
            raise ValueError(
                "SpectraResults: the result states its geometry without its "
                "masses -- equilibrium.masses_amu travels with it")
        if self.equilibrium_polarizability_ang3 is not None:
            a = self.equilibrium_polarizability_ang3 = \
                _reject_complex_then_asarray(
                    self.equilibrium_polarizability_ang3,
                    field="SpectraResults.equilibrium_polarizability_ang3")
            if a.shape != (3, 3) or not np.isfinite(a).all():
                raise ValueError(
                    f"SpectraResults: equilibrium polarizability_ang3 is a "
                    f"3x3 tensor of finite numbers; got {a.tolist()}")

        # THE HESSIAN'S ATOMS, stated and checked (§ 6.6): the free atoms --
        # every atom where the scope is `all`, nothing being held.
        if self.n_atoms_in_hessian is not None and self.hessian_scope:
            if int(self.n_atoms_in_hessian) != len(free_set):
                raise ValueError(
                    f"SpectraResults: hessian_scope {self.hessian_scope!r} "
                    f"holds {len(free_set)} atoms, and n_atoms_in_hessian says "
                    f"{self.n_atoms_in_hessian}")

        # Cross-mode shape consistency.  Allow the empty-modes case
        # (in-progress write before phase 2 -- no harmonic analysis yet).
        if self.modes:
            n_free = len(free_set)
            expected_shape = (n_free, 3)
            for m in self.modes:
                # The dataclass post_init already pinned canonical.shape
                # == display.shape, so checking either is sufficient.
                if m.eigenvector_canonical.shape != expected_shape:
                    raise ValueError(
                        f"SpectraResults: mode {m.index_1based} has eigenvector "
                        f"shape {m.eigenvector_canonical.shape}, expected "
                        f"{expected_shape}"
                    )
            # Cross-mode ES window-size consistency.
            es_window = None
            for m in self.modes:
                if m.electronic_structure is None:
                    continue
                w = m.electronic_structure.window_size
                if es_window is None:
                    es_window = w
                elif w != es_window:
                    raise ValueError(
                        f"SpectraResults: mode {m.index_1based} ES window has "
                        f"size {w}; expected {es_window} to match earlier modes"
                    )

        # THE FORCE CONSTANTS, one finite number in Eh/bohr^2 for each pair
        # of the free atoms' coordinates (§ 6.2, § 6.7), stated with the
        # geometry they were taken at.
        if self.hessian_eh_per_bohr2 is not None:
            self.hessian_eh_per_bohr2 = _reject_complex_then_asarray(
                self.hessian_eh_per_bohr2,
                field=f"SpectraResults.{FORCE_CONSTANTS_KEY}")
            n_free = len(free_set)
            want = (n_free, 3, n_free, 3)
            if self.hessian_eh_per_bohr2.shape != want:
                raise ValueError(
                    f"SpectraResults: {FORCE_CONSTANTS_KEY} is {want} numbers "
                    f"over the {n_free} free atoms' coordinates; got shape "
                    f"{self.hessian_eh_per_bohr2.shape}")
            if not np.isfinite(self.hessian_eh_per_bohr2).all():
                raise ValueError(
                    f"SpectraResults: {FORCE_CONSTANTS_KEY} holds "
                    f"{int((~np.isfinite(self.hessian_eh_per_bohr2)).sum())} "
                    f"numbers that are not finite: each is a finite number "
                    f"in Eh/bohr^2")
            if self.equilibrium_positions_ang is None:
                raise ValueError(
                    f"SpectraResults: {FORCE_CONSTANTS_KEY} without the "
                    f"geometry they were taken at")

        # THE ATOM INDEX MAP, checked by its one reader over these atoms
        # (`model/atom-index.md` § 5) -- after the atom count is.
        self.atom_index_map_stated()
        # THE CHARGES, checked against the free atoms they were taken over.
        if self.partial_charges is not None:
            self.partial_charges = checked_partial_charges(
                self.partial_charges, int(self.n_atoms_total),
                self.free_atom_idxs)
        # THE OPTICAL CITATION, checked in its one shape.
        if self.optical is not None:
            self.optical = checked_optical(self.optical)

    def _modes_with_derived(self) -> List[Dict[str, Any]]:
        """Mode dicts, each with its DERIVED values stated beside the rest --
        the activity classes (a whole-run decision: a mode is active when
        it clears a fraction of the STRONGEST band in its own channel, and
        one mode does not know the others), the zero-point amplitude and
        displacement, and the mode's mechanics -- through the one derivation
        every writer uses (`spectra.derived`, `engines/vibration.md` § 6.6,
        `engines/vibration-record.md` § 3), by the masses the modes were
        weighted by."""
        return with_derived([m.to_dict() for m in self.modes],
                            self._free_masses())

    def _free_masses(self) -> Optional[List[float]]:
        """The free atoms' masses the modes were weighted by, in the free
        list's order (:meth:`atoms_weighted`); ``None`` before any geometry
        exists."""
        weighted = self.atoms_weighted(self.free_atom_idxs)
        return None if weighted is None else weighted[1].tolist()

    def _mode_temperatures(self) -> List[float]:
        """The modes' temperatures (`normal_modes.mode_temperatures`): the
        file's own where it states them, else today's list at the record's
        temperature."""
        return mode_temperatures((self.thermo or {}).get("temperature_K"),
                                 self.mode_temperatures_k)

    def structure_stated(self) -> Optional[Dict[str, Any]]:
        """THE STRUCTURE THE RESULT STATES (§ 6.10): the one it was read or
        built with; ``None`` before any geometry exists (§ 4.9)."""
        return None if self.structure is None else dict(self.structure)

    def atoms_weighted(self, atoms: Optional[Sequence[int]] = None):
        """EACH ATOM AS THE MODES WEIGHT IT -- its element, its species
        label's name (`Structure.chemical_symbols`: prep has made every
        label's name an element, `engines/vibration-record.md` § 3), and its
        mass, the result's own (``equilibrium.masses_amu``, which travels with
        the geometry): ``(elements, masses_amu)`` for the ``atoms`` asked, in
        the order asked -- every atom in the user's order where none are -- or
        ``None`` before any geometry exists.  The one reading the load door's
        element shares (its free atoms alone), :meth:`vibration` (every atom),
        the free atoms' infrared (`spectra.infrared`) and a displacement
        sweep's mode matching ask (§ 6.6)."""
        stated = self.structure_stated()
        if stated is None:
            return None
        structure = _Structure.from_dict(stated)
        symbols = structure.chemical_symbols()
        asked = (range(len(symbols)) if atoms is None
                 else [int(i) for i in atoms])
        masses = np.asarray(self.equilibrium_masses_amu, dtype=float)
        return (tuple(symbols[i] for i in asked),
                np.array([masses[i] for i in asked], dtype=float))

    def vibration(self, read_path: str = "", *,
                  result_sha256: Optional[str] = None):
        """THE RESULT'S MODES AS A PERSON COMPUTES WITH THEM
        (`vibration.Vibration`, `engines/vibration-record.md` § 6): each mode
        over every atom in the user's order, held atoms still, by the masses
        the result states -- each atom by its element (its species label's
        name), each atom's species label and the structure's region labels as
        written, at the geometry the result states, the temperature its
        thermochemistry states and the modes' own temperatures its
        ``modes_thermal`` is at (:meth:`_mode_temperatures`) -- each shared
        field the `Vibration`'s, its modes bound to it, with the structure the
        result states; ``read_path`` the file it was read from and
        ``result_sha256`` the result JSON's
        (`sidecars.spectra.result_sha256_of`, the read door's); and its bonds,
        by the vibration's bond rule (`chemistry.bonds_of`,
        `engines/vibration.md` § 5.10 ①) -- across the cell's boundary by the
        nearest image along each axis the result's engine computes on as
        repeating (`cell.engine_axis_kinds`: none for a molecule in free space)
        -- found here on the host and handed to the `Vibration`, which travels
        beside a job and holds no table of radii.  Refused by name before any
        geometry exists."""
        # ON THE HOST ALONE: the bond rule's module does not travel beside a
        # job, and this read is a person's script's and the web layer's,
        # never a job's.
        from ..chemistry import bonds_of
        weighted = self.atoms_weighted()
        if weighted is None:
            raise ValueError("the result states no geometry yet: its modes "
                             "come with its force constants")
        elements, masses = weighted
        structure = _Structure.from_dict(self.structure_stated())
        # THE AXES AND THE BOX THE ENGINE COMPUTED ON, the reader's one
        # answer (:func:`computed_on`), which the check on read and the
        # bonds ask too.
        kinds, box = computed_on(self.engine, structure)
        positions = np.asarray(structure.positions, dtype=float)
        free = tuple(int(i) for i in self.free_atom_idxs)
        t = (self.thermo or {}).get("temperature_K")
        temperature = None if t is None else float(t)
        labels = tuple(str(e) for e in structure.elements)
        regions = {name: tuple(atoms)
                   for name, atoms in structure.labels().items()}
        temperatures = tuple(self._mode_temperatures())
        # EACH PROBED MODE'S BLOCK WITH ITS DERIVED VALUES, by the one
        # derivation (`spectra.derived`), for its probe (`Mode.probe`).
        rows = self._modes_with_derived()
        modes = tuple(
            Mode(index_1based=int(m.index_1based),
                 frequency_cm1=float(m.frequency_cm1),
                 has_imag=bool(m.has_imag),
                 eigenvector_canonical_per_amu12=np.asarray(
                     m.eigenvector_canonical, dtype=float),
                 probe_record=row["electronic_structure"])
            for m, row in zip(self.modes, rows))
        return Vibration(modes=modes, free_atom_idxs=free, masses_amu=masses,
                         element_symbols=elements, positions_ang=positions,
                         record_temperature_k=temperature,
                         species_labels=labels, regions=regions,
                         mode_temperatures_k=temperatures,
                         read_path=str(read_path), structure=structure,
                         result_sha256=result_sha256,
                         bonds=self._bonds(bonds_of, kinds, elements,
                                           structure),
                         # WHAT `with_masses` DIAGONALISES WITH
                         # (`engines/vibration-record.md` § 6): the force
                         # constants the result stores, and the axes its engine
                         # computed on.
                         hessian_eh_per_bohr2=self.hessian_eh_per_bohr2,
                         engine_axis_kinds=kinds, engine_cell_ang=box,
                         # THE MODES OF ONE FREQUENCY the result states
                         # (§ 4.5).
                         diagonalised_sets=DegenerateSet.of_rows(
                             self.degenerate_sets))

    def _bonds(self, bonds_of, kinds, elements, structure):
        """The structure's bonds as the calculation computed it: the
        vibration's bond rule (``bonds_of``) over the result's geometry, across the cell's
        boundary along each axis the result's engine repeats -- ``kinds``,
        the axes it computed on, the reader's one answer
        (:func:`computed_on`; `model/structure-periodicity.md` § 2.1) --
        the structure's box beside them."""
        return bonds_of(elements, np.asarray(structure.positions, dtype=float),
                        cell=structure.resolve_cell(), axis_kinds=kinds)

    def atom_index_map_stated(self):
        """THE ATOM INDEX MAP the result states, read by the map's one reader
        over the result's atoms (`model/atom-index.md` § 5) -- refused by that
        reader where the result states none, or not one of its atoms."""
        return AtomIndexMap.from_dict(self.atom_index_map,
                                      n_atoms=int(self.n_atoms_total),
                                      source="the result's atom_index_map")

    def to_dict(self) -> Dict[str, Any]:
        structure = self.structure_stated()
        return {
            "schema_version":       int(self.schema_version),
            "engine":               str(self.engine),
            "engine_version":       str(self.engine_version),
            "molbuilder_version":   str(self.molbuilder_version),
            "timestamp":            str(self.timestamp),

            "n_atoms_total":        int(self.n_atoms_total),
            "free_atom_idxs":       [int(i) for i in self.free_atom_idxs],
            # THE HELD ATOMS, stated once: the structure's two held labels
            # (`Structure.held_atoms`) where the structure is stated; as their own list
            # in a file written before any geometry exists (§ 6.10, part 2) --
            # never derived from the count.
            **({"structure": structure} if structure is not None
               else {"frozen_atom_idxs":
                     [int(i) for i in self.frozen_atom_idxs]}),

            # THE MASSES THE MODES ARE WEIGHTED BY stay the analysis's own,
            # beside the structure (§ 6.10, part 1).
            "equilibrium": equilibrium_block(
                (None if self.equilibrium_scf_eh is None
                 else float(self.equilibrium_scf_eh)),
                (None if self.equilibrium_mo_energies_eh is None
                 else self.equilibrium_mo_energies_eh.tolist()),
                (None if self.equilibrium_homo_idx is None
                 else int(self.equilibrium_homo_idx)),
                (None if self.equilibrium_masses_amu is None
                 else self.equilibrium_masses_amu.tolist()),
                (None if self.equilibrium_polarizability_ang3 is None
                 else self.equilibrium_polarizability_ang3.tolist())),

            # THE DERIVED VALUES ride WITH the modes, through the one
            # derivation (`spectra.derived`): the activity classes -- a
            # whole-run judgement, never re-derived as an epsilon in the
            # viewer -- the zero-point amplitude and displacement, and each
            # mode's mechanics: each free atom's share of the motion, the
            # largest zero-point move, the reduced mass and force constant.
            "modes":                self._modes_with_derived(),
            # EACH MODE'S SPREAD AND MEAN QUANTA at the modes' own
            # temperatures (`engines/vibration-record.md` § 3) -- null before
            # the modes exist, stated so from the run's first write (§ 6.5).
            THERMAL_KEY:            thermal_block(
                [m.to_dict() for m in self.modes], self._mode_temperatures()),
            "selected_mode_idxs_1based": [int(i) for i in self.selected_mode_idxs_1based],

            "config":               dict(self.config),

            "methods_text":         str(self.methods_text),
            "bibliography_keys":    [str(k) for k in self.bibliography_keys],

            "phase_frequencies":    str(self.phase_frequencies),
            "phase_relaxation":     str(self.phase_relaxation),
            "relaxation":           dict(self.relaxation),
            "thermo":               dict(self.thermo),
            "removed_motions":      dict(self.removed_motions),
            "degenerate_sets":      [dict(x) for x in self.degenerate_sets],
            "hessian_scope":        str(self.hessian_scope),
            "n_atoms_in_hessian":   (None if self.n_atoms_in_hessian is None
                                     else int(self.n_atoms_in_hessian)),
            "hessian_density_fit":  (None if self.hessian_density_fit is None
                                     else bool(self.hessian_density_fit)),
            "ir_route":             str(self.ir_route),
            "ir_fd_step_ang":       (None if self.ir_fd_step_ang is None
                                     else float(self.ir_fd_step_ang)),
            "raman_route":          str(self.raman_route),
            "raman_fd_step_ang":    (None if self.raman_fd_step_ang is None
                                     else float(self.raman_fd_step_ang)),
            "phase_raman":          str(self.phase_raman),
            "phase_ir":             str(self.phase_ir),
            "phase_es":             str(self.phase_es),
            "engine_metadata":      dict(self.engine_metadata),
            "runtime_info":         dict(self.runtime_info),
            # THE ATOM INDEX MAP, always stated (`model/atom-index.md` § 5.2,
            # F1): the result's own.
            MAP_KEY:                self.atom_index_map_stated().to_dict(),
            "partial_charges":      self.partial_charges,
            "optical":              self.optical,
            # THE FORCE CONSTANTS the modes were diagonalised from
            # (§ 6.2) -- null before the modes exist.
            FORCE_CONSTANTS_KEY:    (None if self.hessian_eh_per_bohr2 is None
                                     else self.hessian_eh_per_bohr2.tolist()),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any], *,
                  label: str = "the result") -> "SpectraResults":
        # A PAYLOAD ALREADY READ BY KEY, by its file's door (:data:`FAMILY`,
        # `execution/job-contracts.md` § 6.1b: a value a reader is handed is
        # already read) -- the result's (`sidecars.spectra.
        # parse_spectra_json`) or its data file's
        # (`spectra.datafile.read_spectra_data`).
        # EVERY KEY A WRITER STATES FROM THE RUN'S FIRST WRITE is read by
        # its name below (§ 6.5, § 6.7): one missing is refused by the
        # reader, naming its block and itself, never read as a default --
        # all but those stated only where known.
        # ``label`` names the file as every note does (`persist.file_label`).
        check_keys(label, d, sorted(RESULT_KEYS),
                   needed=sorted(RESULT_KEYS - STATED_WHERE_KNOWN["result"]
                                 - set(FAMILY.added)))
        eq = d["equilibrium"]
        check_keys(f"{label}: equilibrium", eq, sorted(EQUILIBRIUM_KEYS),
                   needed=sorted(EQUILIBRIUM_KEYS
                                 - STATED_WHERE_KNOWN["equilibrium"]))
        # EACH MODE'S ROW, before its values are compared (§ 6.3, § 6.7): a
        # key it states missing refused naming the mode, and its probe's
        # block naming both -- one not the format's said so, and refused at
        # an acting verb (`persist.check_keys`); a derived value missing is
        # the derivation's check's, which names the mode too.
        for k, m in enumerate(d["modes"], start=1):
            where = f"{label}: mode {k}"
            if not isinstance(m, Mapping):
                raise ValueError(f"{where} is a block of keys, not {m!r}")
            check_keys(where, m, sorted(MODE_KEYS), needed=_MODE_NEEDED)
            if isinstance(m["electronic_structure"], Mapping):
                check_keys(f"{where}, electronic_structure",
                           m["electronic_structure"], sorted(ES_KEYS),
                           needed=_PROBE_STATED)
        # EACH DEGENERATE SET'S ROW BY ITS KEYS (§ 6.7), as each mode's.
        for k, x in enumerate(d["degenerate_sets"], start=1):
            where = f"{label}: degenerate set {k}"
            if not isinstance(x, Mapping):
                raise ValueError(f"{where} is a block of keys, not {x!r}")
            check_keys(where, x, sorted(DEGENERATE_SET_KEYS))
        # THE HELD ATOMS: the file states them in its structure's two held
        # labels (`Structure.held_atoms`), or -- written before any geometry exists
        # (§ 6.10, part 2) -- as `frozen_atom_idxs`.  Stated nowhere, the file
        # is refused: the held set is never derived from the count.
        structure = d.get("structure")
        if "frozen_atom_idxs" in d:
            frozen = [int(i) for i in d["frozen_atom_idxs"]]
        elif isinstance(structure, dict):
            # THROUGH THE STRUCTURE'S OWN DOOR (`model/structure.md` § 2.1:
            # outside the class nobody picks a structure dict apart).
            frozen = _Structure.from_dict(structure).held_atoms(for_spectrum=True)
        else:
            raise ValueError(
                "SpectraResults: neither a structure nor frozen_atom_idxs "
                "states which atoms were held")
        # THE DERIVED VALUES THE FILE STATES ARE ITS INPUTS' (§ 6.6): each
        # computed again by the one derivation, by the masses the modes were
        # weighted by -- the file's own, refused by name where it has modes
        # and states none, as its writer refuses (`derived.free_masses_of`)
        # -- and a file stating another value is refused by name.
        wrong = disagreements(d, free_masses_of(d) if d["modes"] else None)
        # THE MODES ARE THE FORCE CONSTANTS' (§ 6.6): where the file
        # stores the block, the one harmonic path runs on it again at the
        # file's masses and its modes are compared -- on the host, the
        # reader's: the axes its engine computed on are `cell`'s answer.
        # One guard here, the structure's: a block stated without it is
        # refused as the result is built (the geometry they were taken at);
        # one in `modes_disagreements`, a file whose modes do not exist yet.
        if isinstance(structure, dict):
            s = _Structure.from_dict(structure)
            kinds, cell = computed_on(str(d["engine"]), s)
            wrong += modes_disagreements(
                d, masses_amu=d["equilibrium"].get("masses_amu"),
                positions_ang=np.asarray(s.positions, dtype=float),
                axis_kind=kinds, cell=cell)
            # THE SETS ARE THE STRUCTURE'S AND THE MODES' (§ 4.5, § 6.6):
            # read again from the stored modes, at the same axes.
            wrong += sets_disagreements(
                d, masses_amu=d["equilibrium"].get("masses_amu"),
                positions_ang=np.asarray(s.positions, dtype=float),
                species=list(s.elements), axis_kind=kinds, cell=cell)
        if wrong:
            raise ValueError(
                "SpectraResults: the derived values this file states are "
                "not its own inputs' -- "
                + "; ".join(wrong[:5])
                + (f"; and {len(wrong) - 5} more" if len(wrong) > 5
                   else ""))
        return cls(
            schema_version       = int(d["schema_version"]),
            engine               = str(d["engine"]),
            engine_version       = str(d["engine_version"]),
            molbuilder_version   = str(d["molbuilder_version"]),
            timestamp            = str(d["timestamp"]),
            n_atoms_total        = int(d["n_atoms_total"]),
            free_atom_idxs       = [int(i) for i in d["free_atom_idxs"]],
            frozen_atom_idxs      = frozen,
            structure            = (dict(structure) if isinstance(structure, dict)
                                    else None),

            equilibrium_scf_eh         = (None if eq["scf_energy_eh"] is None
                                          else float(eq["scf_energy_eh"])),
            equilibrium_mo_energies_eh = (None if eq["mo_energies_eh"] is None
                                          else np.asarray(eq["mo_energies_eh"], dtype=float)),
            equilibrium_homo_idx       = (None if eq["homo_idx"] is None
                                          else int(eq["homo_idx"])),

            # THE MASSES, stated with the geometry; none before it exists.
            equilibrium_masses_amu     = (
                np.asarray(eq["masses_amu"], dtype=float)
                if "masses_amu" in eq else None
            ),
            equilibrium_polarizability_ang3 = (
                np.asarray(eq["polarizability_ang3"], dtype=float)
                if eq.get("polarizability_ang3") is not None else None),

            modes                = [ModeData.from_dict(m) for m in d["modes"]],
            selected_mode_idxs_1based = [int(i) for i in
                                          d["selected_mode_idxs_1based"]],

            config               = dict(d["config"]),

            methods_text         = str(d["methods_text"]),
            bibliography_keys    = [str(k) for k in d["bibliography_keys"]],

            phase_frequencies    = str(d["phase_frequencies"]),
            phase_relaxation     = str(d["phase_relaxation"]),
            relaxation           = dict(d["relaxation"]),
            thermo               = dict(d["thermo"]),
            removed_motions      = dict(d["removed_motions"]),
            degenerate_sets      = [dict(x) for x in d["degenerate_sets"]],
            hessian_scope        = str(d["hessian_scope"]),
            n_atoms_in_hessian   = (None if d["n_atoms_in_hessian"] is None
                                    else int(d["n_atoms_in_hessian"])),
            hessian_density_fit  = (None if d["hessian_density_fit"] is None
                                    else bool(d["hessian_density_fit"])),
            ir_route             = str(d["ir_route"]),
            ir_fd_step_ang       = (None if d["ir_fd_step_ang"] is None
                                    else float(d["ir_fd_step_ang"])),
            raman_route          = str(d["raman_route"]),
            raman_fd_step_ang    = (None if d["raman_fd_step_ang"] is None
                                    else float(d["raman_fd_step_ang"])),
            phase_raman          = str(d["phase_raman"]),
            phase_ir             = str(d["phase_ir"]),
            phase_es             = str(d["phase_es"]),
            engine_metadata      = dict(d["engine_metadata"]),
            runtime_info         = dict(d["runtime_info"]),
            atom_index_map       = dict(d[MAP_KEY]),
            partial_charges      = _partial_charges_read(d, label),
            optical              = _optical_read(d, label),
            mode_temperatures_k  = _stated_mode_temperatures(d),
            hessian_eh_per_bohr2 = (
                None if d.get(FORCE_CONSTANTS_KEY) is None
                else np.asarray(d[FORCE_CONSTANTS_KEY], dtype=float)),
        )


__all__ = [
    "SCHEMA_VERSION", "FAMILY", "computed_on",
    "PHASE_STEPS", "HELD", "UNDERWAY", "TO_COME", "NOT_HELD",
    "PhaseStanding", "Phases", "phases_of", "result_facts",
    "modes_computed", "modes_left_out", "none_on",
    "checked_optical", "equilibrium_block", "relaxation_block",
    "JudgedForce", "judged_force", "NOT_STATIONARY_CONSEQUENCE",
    "not_stationary_words", "hessian_scope_of", "every_atom_held_words",
    "ModeElectronicStructure",
    "ModeData",
    "ResultModes",
    "result_modes",
    "SpectraResults",
]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.atom_permutation",
                "molbuilder.parse.contract",
                "molbuilder.parse.engines.siesta_grammar",
                "molbuilder.persist",
                "molbuilder.parse.engines._run_ending",
                "molbuilder.runfiles",
                "molbuilder.spectra.derived",
                "molbuilder.spectra.normal_modes",
                "molbuilder.spectra.result_keys",
                "molbuilder.structure",
                "molbuilder.vibration")
