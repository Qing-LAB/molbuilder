"""A HARMONIC MODE'S NUMBERS, AND THE MOLECULE'S MOTION -- every per-mode
quantity, on one oscillator's mechanics (`oscillator`), and the motion built
from them (`engines/vibration-record.md`; `engines/vibration-frames.md`
§ 1-§ 4, § 7; `science/vibrational-averaging.md` § 2, § 2a-§ 2c, § 5.4, § 5.5).

MODULE  vibration (L2; numpy, the constants, the generic tools --
        `oscillator`, `oscillator_state`, `sampling`, `distribution` --
        the frequency-window rule `spectra.selection`, the one harmonic
        path `spectra.normal_modes`, which `Vibration.with_masses` asks --
        with its degenerate sets and its alignment of two calculations'
        modes, which `with_masses` and `Vibration.aligned_to` ask,
        the one table of a share in words, `spectra.activity`, which the
        Raman step's words ask, the one spelling of a frame and of an atom
        in a message, `structure`, and of a unit on a page and what a
        number is, `units`; on the host alone `chemistry`'s mass words,
        which `Vibration.mass_source` asks; nothing else of molbuilder)
ROLE    from what a result states of a mode -- its frequency, whether it is
        imaginary, its canonical eigenvector over the free atoms, the masses
        the modes were weighted by -- every quantity of the mode:

        * its zero-point amplitude ``Q_zp = sqrt(hbar / 2 omega)``, from any
          frequency (§ 2b.1), its mean number of quanta and its spread at a
          temperature (§ 2, § 2a);
        * its geometry: the pattern over every atom, each atom's move for a
          coordinate ``u_A = Q L_A`` and the coordinate back by the
          mass-weighted projection ``Q = sum_A m_A L_A . u_A`` (§ 2b.2), the
          displaced geometry ``R + Q L``, the largest move and the atom that
          moves most, the largest at the zero-point amplitude, and the
          outermost move of a set of coordinates -- its one formula
          (:func:`outermost_move_ang`) and the probe's sentence of it
          (:func:`outer_nodes_words`);
        * whether it is imaginary -- its wavenumber negative -- and a
          quantity's change along it from the quantity's derivative with
          respect to each atom's coordinates, ``sum_k (dX/dR_k) . L_k``
          (`engines/vibration-record.md` § 2: the one flag both engines state,
          the one projection the PySCF infrared and Raman and the free atoms'
          infrared view take -- SIESTA's Raman, a difference along the mode
          itself, is not one);
        * each atom's share of its motion, ``m_A |L_A|^2`` over the total,
          and those shares summed by any grouping -- element, species label,
          region (`engines/vibration-record.md` § 3);
        * the Raman step (`engines/vibration-siesta-run.md` § 3 and § 9): its
          two rules (:data:`RAMAN_STEPS`), each mode's ``dQ`` by the
          rule (:func:`raman_step_q`), the modes computed the rule could not
          take (:func:`modes_the_step_could_not_take`) and the step in
          words (:func:`raman_step_words`);
        * its reduced mass and force constant by Gaussian's convention, and
          its spread and mean quanta over a list of temperatures (the row
          the record states, `engines/vibration-record.md` § 3);
        * a mode's state -- a chain of steps or a distribution of the
          generic tools (`oscillator_state`, `distribution`) bound to the
          mode (:meth:`Mode.bind`, `engines/vibration-frames.md` § 2): its
          distribution in the mode's unit, its draws from the mode's own
          stream of a seed, its frames as geometries, the weights of frames
          placed elsewhere and their words (§ 5.4), each atom's move;
        * what a straight line does to each bond (`engines/vibration-frames.md`
          § 4.1; `engines/vibration.md` § 5.10 ①): each bond's change per
          unit ``Q``, its zero-point width, and at a frame its change split
          into the first-order part and its straight-line stretch, with the
          sentence where the stretch exceeds the width (:func:`bond_stretches_of`,
          :class:`BondStretches`) -- over the bonds its reader hands the
          :class:`Vibration` (`chemistry.bonds_of`, the host's rule);
        * the PySCF probe's (`engines/vibration-record.md` § 4): its nodes
          and weights, the thermal state's own rule at the probe's
          temperature (:func:`probe_rule`, the counts offered
          :data:`OFFERED_NODES`), its record's derived values -- each
          orbital's average over the state and its shift, its mark
          (:func:`probe_derivations`) -- and its views across the nodes
          (:class:`Probe`, ``m.probe``);
        * :class:`Mode` and :class:`Vibration`, the view of a result a person
          computes with (`postprocess.vibration`, `engines/vibration-record.md`
          § 6) -- the shared fields the vibration's, the modes at other masses
          an isotope's (:meth:`Vibration.with_masses`: the result's force
          constants through the one harmonic path, `spectra.normal_modes`) --
          its modes of one frequency (:class:`DegenerateSet`, a set's total of
          a strength :func:`degenerate_set_totals`), a set turned
          (:meth:`Vibration.with_set_turned`), its modes in another
          calculation's order (:meth:`Vibration.aligned_to`,
          :class:`AlignedMode`) -- and the molecule's motion: the modes that
          move, a list or chosen in steps (:class:`ModeSelection`), a state
          bound to each mode, each drawn on its own (:class:`Motion`), its
          snapshots and their analyses (:class:`Snapshots`).
USED-BY the PySCF vibration deck's probe -- its node and its imaginary
        mode said in the views' words (:func:`node_words`,
        :func:`imaginary_probe_words`) -- and its infrared and Raman
        projections (imported from ``mb_pyscf.pyz``; the deck's writer,
        `pyscf.vibration_deck`, names the calls on the host), the imaginary flag
        of the modes' one assembly both routes call
        (`spectra.results.result_modes`), the
        free atoms' infrared view (`spectra.infrared`),
        the result's derived values (`spectra.derived`) and its data file's
        (`spectra.datafile`: the thermal row's names, the imaginary flag),
        modes named in a message (:func:`modes_words`: the Methods paragraph,
        prep's probe list, `validation.spectra`), the Raman step's
        other readers -- prep's count line (`siesta.vibration_phases`), the
        Raman view (`spectra.raman`), the Methods paragraph
        (`spectra.methods`), the reader of a result's optical citation
        (`spectra.results`) -- the motion toolkit's frame sets
        (`vibration_frames`: the writer and reader, the doors' set, the
        outermost move, the weights for a set's rows), the SIESTA
        vibration's Raman displacements by their step
        (`spectra.siesta_vibration`), the
        spectrum tab's load door (`web.blueprints.spectra`), the node
        counts the `frameset from-mode` command offers (`cli`), the probe's
        derived keys the result's names hold (`spectra.result_keys`), a result's
        modes (`spectra.results.SpectraResults.vibration`) and the script
        door (`postprocess`: `vibration`, `degenerate_set_totals`, and the
        Raman step's rules and words handed on); a result's sets read as
        :class:`DegenerateSet` -- by the reader, the infrared and Raman views
        with their sets' totals (`spectra.infrared`, `spectra.raman`) and the
        displacement sweep, which matches two stages' modes as
        :meth:`Vibration.aligned_to` does (`spectra.displacement_sweep`)
TRAVELS in both bundles -- the PySCF script's and a SIESTA vibration's
        (`runwrap.members`) -- so it imports the constants, the generic
        tools, the window rule and its words, the harmonic path, the share
        words, the structure's spellings and the units table two ways
        (:data:`TRAVELS_WITH`; the window beside a job as
        ``mode_selection``), and nothing else of molbuilder there.  The
        masses and element symbols it takes are its caller's: a result's
        own (`equilibrium.masses_amu`), or the reader's table for a result
        that states none (`chemistry`, which does not travel); the words of
        its masses (`Vibration.mass_source`) are the host's, asked there
        alone.

**Every temperature is explicit** (the user, 2026-11-22,
`engines/vibration-record.md` § 9, item 6): a call given one uses it, and one
taken is said -- the rule's one table is `engines/vibration-frames.md` § 2
(:attr:`ModeDistribution.temperature_from`).
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# TWO WAYS, because this module travels beside the job (see the header).
# The mechanics are one oscillator's (`oscillator`), a state's steps
# `oscillator_state`'s, the distributions `distribution`'s, the seed's
# streams and the arrays' statistics `sampling`'s, what a number is
# `units`' -- each asked here, and by every other reader directly
# (`engines/vibration-frames.md` § 1).
try:                                        # inside molbuilder
    from .constants import FORCE_CONSTANT_MDYN_ANG_PER_AMU_CM2, HARTREE_CM1
    from .oscillator import (
        Oscillator, _checked_frequency,
        checked_temperature_k, bose_einstein_mean_quanta, spread_of_quanta,
        thermal_spread_amu12_ang, zero_point_amplitude_amu12_ang)
    from .oscillator_state import Chain, OscillatorState, thermal
    from .sampling import (_checked_seed, _count_words, even_odd_parts,
                           mean_with_error,
                           normal_stream, pair_means)
    from .distribution import (Distribution, PointWeights, _checked_points,
                               of_state, rule_degree)
    from .spectra.activity import share_words
    from .spectra.normal_modes import (aligned_modes, degenerate_set_rows,
                                       degenerate_sets, eigenvalues_of,
                                       frequencies_cm1, modes_of_block)
    from .spectra.selection import frequency_range_words, select_modes
    from .structure import atom_words, frame_words
    from .units import (UNIT_ON_A_PAGE, finite_number, given_words,
                        whole_number)
except ImportError:                         # beside a job, in a bundle
    from constants import (  # type: ignore[no-redef]
        FORCE_CONSTANT_MDYN_ANG_PER_AMU_CM2, HARTREE_CM1)
    from oscillator import (  # type: ignore[no-redef]
        Oscillator, _checked_frequency,
        checked_temperature_k, bose_einstein_mean_quanta, spread_of_quanta,
        thermal_spread_amu12_ang, zero_point_amplitude_amu12_ang)
    from oscillator_state import (  # type: ignore[no-redef]
        Chain, OscillatorState, thermal)
    from sampling import (  # type: ignore[no-redef]
        _checked_seed, _count_words, even_odd_parts, mean_with_error,
        normal_stream,
        pair_means)
    from distribution import (  # type: ignore[no-redef]
        Distribution, PointWeights, _checked_points, of_state, rule_degree)
    from activity import share_words  # type: ignore[no-redef]
    from normal_modes import (  # type: ignore[no-redef]
        aligned_modes, degenerate_set_rows, degenerate_sets, eigenvalues_of,
        frequencies_cm1, modes_of_block)
    from mode_selection import (  # type: ignore[no-redef]
        frequency_range_words, select_modes)
    from structure import atom_words, frame_words  # type: ignore[no-redef]
    from units import (  # type: ignore[no-redef]
        UNIT_ON_A_PAGE, finite_number, given_words, whole_number)

#: A MODE'S COORDINATE'S UNIT AS A SENTENCE WRITES IT -- the units table's
#: (`units.UNIT_ON_A_PAGE`), the one spelling every page and line shows.
_Q_UNIT = UNIT_ON_A_PAGE["amu^1/2 angstrom"]
#: ...and a wavenumber's, the table's too...
_WAVENUMBER_UNIT = UNIT_ON_A_PAGE["cm-1"]
#: ...and a length's -- an atom's move, a bond's stretch and width.
_LENGTH_UNIT = UNIT_ON_A_PAGE["angstrom"]


# --------------------------------------------------------------------- #
#  A mode's thermal row: the oscillator's mechanics at its temperatures  #
# --------------------------------------------------------------------- #

#: THE NAMES A MODE'S THERMAL ROW GOES BY -- :attr:`Mode.thermal`'s keys and
#: the record's ``modes_thermal`` block's (`engines/vibration.md` § 6.2): the
#: temperatures, and the spread and mean quanta at each.
THERMAL_ROW_KEYS = ("temperature_k", "thermal_spread_amu12_ang", "mean_quanta")

#: WHY A VIBRATION GIVES NO MODES AT OTHER MASSES: a result that holds no
#: modes yet -- a run still going, or stopped before its force constants,
#: nothing to diagonalise.
NO_MODES_YET = ("the result holds no modes yet -- its vibration is still "
                "running, or stopped before its force constants")


def thermal_row(frequency_cm1: float, has_imag: bool,
                temperatures_k: Sequence[float]):
    """A mode's spread and mean quanta at each of ``temperatures_k`` --
    ``(spreads, quanta)``, lists in amu½·Å and quanta, or ``(None,
    None)`` for an imaginary mode, which holds no thermal state: the row the
    record states over the modes' own temperatures
    (`engines/vibration-record.md` § 3)."""
    q = zero_point_amplitude_amu12_ang(frequency_cm1, has_imag)
    if q is None:
        return None, None
    quanta = [bose_einstein_mean_quanta(frequency_cm1, t)
              for t in temperatures_k]
    return [spread_of_quanta(q, n) for n in quanta], quanta


def thermal_spread_of(mode: Mapping[str, Any],
                      temperature_k: float) -> Optional[float]:
    """A mode row's thermal spread at ``temperature_k``, from the values the
    row states -- its zero-point amplitude and its frequency, both keys of
    every row a readable result states -- or ``None`` for a mode with no
    zero-point amplitude, an imaginary one: what the spectrum tab's load
    door serves per mode (`web/spectra.md` § 4.1)."""
    temperature_k = checked_temperature_k(temperature_k)
    q = mode["zero_point_amplitude_amu12_ang"]
    if q is None:
        return None
    return thermal_spread_amu12_ang(float(q), float(mode["frequency_cm1"]),
                                    temperature_k)


# --------------------------------------------------------------------- #
#  The geometry: a coordinate to each atom's move, and back              #
# --------------------------------------------------------------------- #

def mode_over_atoms(mode_free, free_idxs, n_atoms) -> np.ndarray:
    """A mode's pattern over EVERY atom -- its canonical eigenvector on the
    free atoms, zero on every held one, so no held atom moves
    (`engines/vibration.md` § 5.10 ③, `engines/vibration-siesta-run.md` § 3):
    shape ``(n_atoms, 3)``."""
    rows = np.zeros((int(n_atoms), 3))
    rows[list(free_idxs)] = np.asarray(mode_free, dtype=float)
    return rows


def _row_lengths(mode_rows) -> np.ndarray:
    """Each atom's ``|L_A|``, the length of its row of the mode, in Å per
    amu½·Å."""
    return np.linalg.norm(np.asarray(mode_rows, dtype=float), axis=1)


def largest_move(mode_rows) -> float:
    """How far the atom that moves most moves per unit ``Q``: ``max_A
    |L_A|``, the largest of the mode's per-atom vector LENGTHS, in Å per
    amu½·Å -- the one meaning of "the largest move"
    (`engines/vibration-record.md` § 2).  ``mode_rows`` is the mode's pattern,
    a row per atom (the free atoms' or every atom's)."""
    return float(_row_lengths(mode_rows).max())


def most_moving_atom(mode_rows) -> int:
    """THE ATOM THAT MOVES MOST in a mode -- the row of ``mode_rows`` whose
    length :func:`largest_move` measures, by its index in the rows' order
    (from 0; the first of equal ones): the one rule the spectrum tab's line
    under the mode box names its atom by (`web/spectra.md` § 4.2)."""
    return int(_row_lengths(mode_rows).argmax())


def outermost_move_ang(q_amu12_ang, mode_rows) -> float:
    """THE OUTERMOST MOVE -- its one formula (`engines/vibration-frames.md`
    § 4): the largest single atom's move at the outermost of the
    coordinates ``q_amu12_ang`` along one mode, ``|q_out| max_A |L_A|``, in
    Å -- ``mode_rows`` the mode's pattern (:func:`largest_move`).  Asked by a
    state's frames (:meth:`ModeDistribution.outermost_move`), the probe's
    views (:attr:`Probe.largest_move_ang`) and the PySCF script as it
    probes each mode.  A coordinate that is no finite number is refused by
    name (`distribution._checked_points`)."""
    q = np.abs(_checked_points(q_amu12_ang))
    return float(q.max()) * largest_move(mode_rows)


def outer_nodes_words(move_ang: float) -> str:
    """THE PROBE'S OUTER MOVE IN WORDS (`engines/vibration-record.md` § 4):
    *the outer nodes move an atom by at most 0.0575 Å* -- the one sentence the
    probe's views say (:attr:`Probe.said`) and the PySCF script prints as it
    probes."""
    return (f"the outer nodes move an atom by at most {float(move_ang):.4f} "
            f"{_LENGTH_UNIT}")


def q_for_largest_move(mode_rows, move_ang: float) -> float:
    """The coordinate ``Q`` in amu½·Å at which the atom that moves most
    moves ``move_ang`` Å: ``move / max_A |L_A|`` (:func:`largest_move`) --
    a SIESTA Raman phase's ``±δQ`` under the force-constant step, and an
    imaginary mode's under the zero-point one (:func:`raman_step_q`,
    `engines/vibration-siesta-run.md` § 3)."""
    return float(move_ang) / largest_move(mode_rows)


#: THE RAMAN STEP'S TWO RULES (`engines/vibration-raman.md` § 1;
#: `science/vibrational-optical-response.md` § 3.2, § 3.2b) -- the catalogue's
#: *Raman step* choices, as the force-constant deck's `vibration` block states
#: them: every mode's most-moving atom pushed by the force-constant run's own
#: step, or each mode pushed a fraction of its own zero-point amplitude.
#: ``zero_point_fraction`` is the second rule's key, a name the files and the
#: template store; the words a person reads say *zero-point amplitude*
#: (:func:`raman_step_words`).
RAMAN_STEP_FORCE_CONSTANT = "force_constant_step"
RAMAN_STEP_ZERO_POINT = "zero_point_fraction"
RAMAN_STEPS = (RAMAN_STEP_FORCE_CONSTANT, RAMAN_STEP_ZERO_POINT)


def raman_step_fraction(rule: str,
                        zero_point_fraction: Optional[float]
                        ) -> Optional[float]:
    """THE RAMAN STEP'S RULE CHECKED -- the one check of a step's shape:
    :func:`raman_step_q` and :func:`raman_step_words` make it, and the
    reader of a record's optical citation asks it
    (`spectra.results.checked_optical`, beside its own condition).  Under
    :data:`RAMAN_STEP_ZERO_POINT` its fraction, a number above 0
    (`units.finite_number`: numpy's too, never a truth value or a
    text); under :data:`RAMAN_STEP_FORCE_CONSTANT` ``None``, a fraction
    given read by no rule; a rule not one of :data:`RAMAN_STEPS`, or the
    fraction not a positive number under its rule, refused by name
    (``ValueError``)."""
    if rule == RAMAN_STEP_ZERO_POINT:
        f = finite_number(zero_point_fraction)
        if f is None or f <= 0.0:
            raise ValueError(f"the Raman step {rule!r} takes a zero-point "
                             f"fraction above 0, not "
                             f"{given_words(zero_point_fraction)}")
        return f
    if rule == RAMAN_STEP_FORCE_CONSTANT:
        return None
    raise ValueError(f"the Raman step is one of {', '.join(RAMAN_STEPS)}, "
                     f"not {rule!r}")


def raman_step_q(rule: str, mode_rows, *, delta_ang: float,
                 frequency_cm1: float, has_imag: bool,
                 zero_point_fraction: Optional[float] = None
                 ) -> Tuple[float, str]:
    """A SIESTA RAMAN PHASE'S ``δQ`` FOR ONE MODE, by the step's rule, and the
    rule it was taken by -- ``(dq, rule)``, amu½·Å: under
    :data:`RAMAN_STEP_FORCE_CONSTANT`, ``δ / max_A |L_A|`` -- the atom that
    moves most moves the force-constant step ``delta_ang``
    (:func:`q_for_largest_move`); under :data:`RAMAN_STEP_ZERO_POINT`,
    ``f Q_zp`` at the mode's frequency, ``f`` the ``zero_point_fraction`` --
    an imaginary mode, which has no zero-point amplitude, taking the
    force-constant step, and that rule returned beside it.  A rule not one of
    :data:`RAMAN_STEPS`, or the fraction not a positive number under its
    rule, is refused by name (:func:`raman_step_fraction`)."""
    f = raman_step_fraction(rule, zero_point_fraction)
    if f is not None:
        q_zp = zero_point_amplitude_amu12_ang(frequency_cm1, has_imag)
        if q_zp is not None:
            return f * q_zp, RAMAN_STEP_ZERO_POINT
    return q_for_largest_move(mode_rows, delta_ang), RAMAN_STEP_FORCE_CONSTANT


def modes_the_step_could_not_take(optical: Mapping[str, Any],
                                  modes: Sequence[Any],
                                  computed: Sequence[int]) -> List[int]:
    """THE MODES COMPUTED THAT THE RAMAN STEP'S RULE COULD NOT TAKE -- an
    imaginary mode under the zero-point fraction, which has no zero-point
    amplitude -- by the rule's own answer (:func:`raman_step_q`, the rule
    each mode took, as the plan step pushed it): ``optical`` a result's
    optical citation (its ``step`` and ``displacement_ang``), ``modes`` the
    result's modes (``index_1based``, ``eigenvector_canonical``,
    ``frequency_cm1``, ``has_imag``), ``computed`` the modes its calls
    computed (`results.modes_computed`) -- never a mode left out, which was
    never pushed (`engines/vibration-raman.md` § 3).  The list the step's words
    name (:func:`raman_step_words`): the Raman view's and the Methods
    paragraph's."""
    step = optical["step"]
    by_index = {int(m.index_1based): m for m in modes}
    computed_modes = [by_index[int(k)] for k in computed]
    return [int(m.index_1based) for m in computed_modes
            if raman_step_q(step["rule"], m.eigenvector_canonical,
                            delta_ang=float(optical["displacement_ang"]),
                            frequency_cm1=m.frequency_cm1,
                            has_imag=m.has_imag,
                            zero_point_fraction=step["zero_point_fraction"]
                            )[1] != step["rule"]]


def raman_step_words(rule: str, *, delta_ang: Optional[float] = None,
                     zero_point_fraction: Optional[float] = None,
                     imaginary_modes: Sequence[int] = ()) -> str:
    """THE RAMAN STEP IN WORDS -- the one wording prep's count line, the
    Methods paragraph and the Raman view say it in: *the force-constant
    displacement, 0.02117 Å for each mode's most-moving atom*, or *half
    of each mode's zero-point amplitude* (past the whole amplitude, *2 times
    each mode's zero-point amplitude*), the imaginary modes ``imaginary_modes``
    (1-based) named as taking the force-constant displacement.  A rule not
    one of :data:`RAMAN_STEPS`, or the fraction not a positive number under
    its rule, is refused by name, as :func:`raman_step_q` refuses it
    (:func:`raman_step_fraction`)."""
    fraction = raman_step_fraction(rule, zero_point_fraction)
    fc = "the force-constant displacement"
    if delta_ang is not None:
        fc += (f", {float(delta_ang):.4g} {_LENGTH_UNIT} for each mode's "
               f"most-moving atom")
    if fraction is None:
        return fc
    # A SHARE is said by the one table; a step past the whole amplitude, a
    # multiple of it -- never "2 of each".
    out = (f"{share_words(fraction)} of each mode's zero-point amplitude"
           if fraction <= 1.0 else
           f"{fraction:g} times each mode's zero-point amplitude")
    if imaginary_modes:
        names = ", ".join(str(int(k)) for k in imaginary_modes)
        plural = "s" if len(imaginary_modes) > 1 else ""
        out += (f" (mode{plural} {names}, imaginary, with no zero-point "
                f"amplitude: {fc})")
    return out


def atom_moves(mode_rows, q: float) -> np.ndarray:
    """Every atom's move at the coordinate ``q`` (amu½·Å), in Å along x,
    y, z: ``u_A = q L_A`` -- a held atom's row is zero (§ 2b.2)."""
    return float(q) * np.asarray(mode_rows, dtype=float)


def displaced(positions, mode_rows, q: float) -> np.ndarray:
    """Every atom moved along the mode by ``q`` (amu½·Å): ``R + q L`` --
    the one displacement rule the frame-set maker and a SIESTA Raman
    phase's plan apply."""
    return np.asarray(positions, dtype=float) + atom_moves(mode_rows, q)


def coordinate_of(mode_rows, masses_amu, moves_ang) -> float:
    """The coordinate a set of atom moves gives along the mode, by the
    mass-weighted projection ``Q = sum_A m_A L_A . u_A`` (§ 2b.2) -- exact
    for moves along the mode, since the modes are orthonormal with the
    masses; the part of a move along other modes projects to nothing."""
    rows = np.asarray(mode_rows, dtype=float)
    masses = np.asarray(masses_amu, dtype=float).reshape(-1)
    moves = np.asarray(moves_ang, dtype=float)
    if masses.shape[0] != rows.shape[0]:
        raise ValueError(f"{masses.shape[0]} masses for a mode over "
                         f"{rows.shape[0]} atoms")
    if moves.shape != rows.shape:
        raise ValueError(f"the moves are a row of x, y, z per atom, every "
                         f"atom's -- shape {rows.shape}; got {moves.shape}")
    return float(np.einsum("a,ai,ai->", masses, rows, moves))


def is_imaginary(frequency_cm1: float) -> bool:
    """WHETHER A MODE IS IMAGINARY -- the one rule
    (`engines/vibration-record.md` § 2): its wavenumber negative, ``nu < 0``.
    Every route carries a frequency in one sign, ``sign(lambda)
    sqrt(|lambda|)`` of the mass-weighted Hessian's eigenvalue
    (`normal_modes.signed_omega`), so a saddle's mode is a negative number, and
    a zero frequency -- no curvature -- is not imaginary.  Asked for each
    mode's ``has_imag`` by the modes' one assembly both routes call
    (`spectra.results.result_modes`), by :meth:`Vibration.with_masses` for the
    modes it diagonalises at other masses, and by a probe's views for a mode
    set at another frequency."""
    return bool(float(frequency_cm1) < 0.0)


def projected_on_mode(derivative, mode_rows) -> np.ndarray:
    """A QUANTITY'S CHANGE ALONG A MODE, from its change with each atom's
    coordinates -- the one projection of a derivative onto a mode
    (`engines/vibration-record.md` § 2): ``dX/dQ = sum_k (dX/dR_k) . L_k``.
    ``derivative`` holds ``dX/dR_k`` with respect to each atom's x, y, z, shape
    ``(atoms, 3, ...)`` -- the trailing axes the quantity's own: none for a
    charge, three for a dipole, three by three for a polarizability;
    ``mode_rows`` the mode's canonical rows over the same atoms, in amu⁻½
    (``sum_k m_k |L_k|^2 = 1``), shape ``(atoms, 3)``.  The change is per
    amu½·Å, in the quantity's shape -- a number, a vector, a tensor.  Asked by
    the PySCF script for the infrared and the Raman (its ``DMU_DR``,
    ``DALPHA_DR``) and by the free atoms' infrared view
    (`spectra.infrared`)."""
    d = np.asarray(derivative, dtype=float)
    rows = np.asarray(mode_rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 3 or d.shape[:2] != rows.shape:
        raise ValueError(
            f"a derivative with respect to each atom's x, y, z, shape (atoms, "
            f"3, ...), and the mode's row of each of those atoms, (atoms, 3): "
            f"got {d.shape} and {rows.shape}")
    return np.einsum("ka...,ka->...", d, rows)


def motion_shares_of(mode_rows, masses_amu) -> np.ndarray:
    """Each atom's share of a mode's motion: ``m_A |L_A|^2`` over its sum
    across the atoms -- the kinetic energy's share, the same at every phase
    of the motion, so a property of the mode (`engines/vibration-record.md`
    § 3); for the canonical form, over the free atoms, the sum is 1 already.  A
    row and a mass per atom, the shares in the rows' order, summing to 1; all 0
    for a mode with no motion."""
    rows = np.asarray(mode_rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError(f"a mode is a row of x, y, z per atom; got the "
                         f"shape {rows.shape}")
    masses = np.asarray(masses_amu, dtype=float).reshape(-1)
    if masses.shape[0] != rows.shape[0]:
        raise ValueError(
            f"{rows.shape[0]} rows of the mode and {masses.shape[0]} masses: "
            f"the mode does not match its atoms")
    weight = masses * np.einsum("ai,ai->a", rows, rows)
    total = float(weight.sum())
    return np.zeros_like(weight) if total <= 0.0 else weight / total


def shares_by(groups: Sequence[Any], shares) -> Dict[str, float]:
    """The shares of :func:`motion_shares_of` summed by each atom's group --
    its element, its species label -- or groups, a tuple of them (the
    structure's regions, which may overlap; an atom in none adds to none):
    one entry per share, the sums largest first; a mode with no motion
    gives ``{}``."""
    values = np.asarray(shares, dtype=float).reshape(-1)
    if len(groups) != values.shape[0]:
        raise ValueError(f"{values.shape[0]} shares and {len(groups)} "
                         f"groups: the mode does not match its atoms")
    if not values.any():
        return {}
    summed: Dict[str, float] = {}
    for group, share in zip(groups, values):
        for name in ((group,) if isinstance(group, str) else group):
            summed[str(name)] = summed.get(str(name), 0.0) + float(share)
    return dict(sorted(summed.items(), key=lambda kv: -kv[1]))


def zero_point_displacement_ang(frequency_cm1: float, has_imag: bool,
                                mode_rows) -> Optional[np.ndarray]:
    """Each atom's move at the zero-point amplitude, in Å, a row per row of
    ``mode_rows`` -- ``u_A = Q_zp L_A`` (§ 2b.2, `engines/vibration.md`
    § 6.3); ``None`` for an imaginary mode, which has no zero-point
    amplitude."""
    q = zero_point_amplitude_amu12_ang(frequency_cm1, has_imag)
    return None if q is None else atom_moves(mode_rows, q)


def largest_zero_point_move_ang(frequency_cm1: float, has_imag: bool,
                                mode_rows) -> Optional[float]:
    """The largest single atom's move at the zero-point amplitude, in Å --
    ``Q_zp`` times the longest row (`engines/vibration-record.md` § 3);
    ``None`` for an imaginary mode, which has no zero-point amplitude."""
    q = zero_point_amplitude_amu12_ang(frequency_cm1, has_imag)
    return None if q is None else q * largest_move(mode_rows)


def reduced_mass_amu(mode_rows) -> Optional[float]:
    """The mode's reduced mass by Gaussian's convention [Ochterski1999],
    ``mu = 1 / sum_A |L_A|^2`` over the canonical form's rows, in amu --
    what Gaussian prints beside every frequency, so a person compares the
    two directly (`engines/vibration-record.md` § 3); for H2's stretch the
    atom's mass, 1.008.  ``None`` for a mode with no motion, which has none --
    the record states it ``null``."""
    rows = np.asarray(mode_rows, dtype=float)
    total = float(np.einsum("ai,ai->", rows, rows))
    return 1.0 / total if total > 0.0 else None


def force_constant_mdyn_per_ang(frequency_cm1: float,
                                reduced_mass: Optional[float]
                                ) -> Optional[float]:
    """The mode's force constant by Gaussian's convention, ``k = mu omega^2``
    in mdyn/Å (`constants.FORCE_CONSTANT_MDYN_ANG_PER_AMU_CM2`) -- an
    imaginary mode's positive, ``mu |omega|^2``, as Gaussian prints it;
    ``None`` where the mode has no reduced mass (:func:`reduced_mass_amu`)."""
    if reduced_mass is None:
        return None
    nu = float(frequency_cm1)
    return FORCE_CONSTANT_MDYN_ANG_PER_AMU_CM2 * float(reduced_mass) * nu * nu


# --------------------------------------------------------------------- #
#  What a straight line does to each bond (`engines/vibration-frames.md` #
#  § 4.1; science § 2b.6)                                                #
# --------------------------------------------------------------------- #
#
# WHICH ATOMS ARE BONDED IS NOT DECIDED HERE: the vibration's bond rule is
# `chemistry.bonds_of` (covalent radii x 1.2, the user's of 2026-11-28),
# asked on the host where a result is read and handed to the `Vibration` as
# its ``bonds`` -- this module travels beside a job and holds no table.

def _pairs(bonds) -> np.ndarray:
    """The bonds as an array of ``(a, b)`` rows -- (bonds, 2) integers."""
    return np.asarray(list(bonds), dtype=int).reshape(-1, 2)


def _separations(pos: np.ndarray, pairs: np.ndarray, images) -> np.ndarray:
    """Each bond's vector, ``R_a - R_b - t_ab`` -- ``t_ab`` the translation
    of ``b``'s image the bond reaches, zero inside the cell (`chemistry.Bond`;
    `engines/vibration.md` § 5.10 ①)."""
    sep = pos[pairs[:, 0]] - pos[pairs[:, 1]]
    if images is not None:
        sep = sep - np.asarray(images, dtype=float).reshape(-1, 3)
    return sep


def bond_rates(positions, bonds, mode_rows, images=None) -> np.ndarray:
    """EACH BOND'S CHANGE PER UNIT ``Q`` for each mode, in Å per
    amu½·Å (`engines/vibration.md` § 5.10 ①): ``b = (L_a - L_b) .
    e_ab``, ``e_ab`` the bond's direction, ``R_a - R_b - t_ab`` over its
    length -- the bond's first-order change.  ``positions`` a row per atom;
    ``bonds`` ``(a, b)`` pairs; ``mode_rows`` the modes' patterns over every
    atom (modes x atoms x 3, a held atom's rows zero); ``images`` each
    bond's ``t_ab``, the translation of ``b``'s image it reaches (none:
    every bond inside the cell).  Returns (modes, bonds)."""
    pos = np.asarray(positions, dtype=float)
    pairs = _pairs(bonds)
    rows = np.asarray(mode_rows, dtype=float).reshape(-1, pos.shape[0], 3)
    a, b = pairs[:, 0], pairs[:, 1]
    sep = _separations(pos, pairs, images)
    e = sep / np.linalg.norm(sep, axis=1)[:, None]
    return np.einsum("kbi,bi->kb", rows[:, a] - rows[:, b], e)


def bond_stretches_of(positions, bonds, mode_rows, q_amu12_ang, images=None
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """THE ONE PER-BOND RULE (`engines/vibration-frames.md` § 4.1; science
    § 2b.6): at each frame -- each row of coordinates ``q_amu12_ang``
    (frames x modes) along the modes whose patterns are ``mode_rows``
    (modes x atoms x 3) -- each bond's change ``|sep + sum_k q_k (L_k,a -
    L_k,b)| - |sep|``, ``sep = R_a - R_b - t_ab`` the bond's vector (``images``
    each bond's ``t_ab``, as :func:`bond_rates` takes them), its
    first-order part ``sum_k s_k q_k`` (:func:`bond_rates`), and the
    straight-line stretch, the change less that part -- never below zero,
    about ``d^2 / 2r`` for a move ``d`` across a bond of length ``r``
    (science § 2b.6).  Returns ``(change, first_order,
    straight_line_stretch)``, each (frames, bonds), in Å.

    NEVER BELOW ZERO, EXACTLY (science § 2b.6's bound): the change and its
    first-order part are taken from the same ``s``, ``e`` and image, so
    ``|s + D| >= (s + D) . e = r + b q`` holds and a difference below zero
    is the last digit's rounding of an exact zero -- a pure stretch's --
    taken here, once, as zero, so every view and door reads it so."""
    pos = np.asarray(positions, dtype=float)
    pairs = _pairs(bonds)
    rows = np.asarray(mode_rows, dtype=float).reshape(-1, pos.shape[0], 3)
    q = np.atleast_2d(np.asarray(q_amu12_ang, dtype=float))
    a, b = pairs[:, 0], pairs[:, 1]
    sep = _separations(pos, pairs, images)
    moved = sep[None] + np.einsum("fk,kbi->fbi", q, rows[:, a] - rows[:, b])
    change = np.linalg.norm(moved, axis=-1) - np.linalg.norm(sep, axis=1)[None]
    first = q @ bond_rates(pos, pairs, rows, images)
    return change, first, np.maximum(change - first, 0.0) + 0.0


def _bond_words(atoms: Tuple[int, int], elements: Tuple[str, str],
                across: bool = False) -> str:
    """A bond as a message says it: ``O–H (atom indices 1 (O), 5 (H))`` --
    its atoms in the one spelling of an atom in a message,
    `structure.atom_words` (`model/atom-index.md` § 1), and *across the cell's
    boundary* where it reaches an image."""
    (a, b), (ea, eb) = atoms, elements
    return (f"{ea}–{eb} ({atom_words((a, b), {a: ea, b: eb})})"
            + (" across the cell's boundary" if across else ""))


@dataclass(frozen=True, eq=False)
class BondStretches:
    """WHAT A STRAIGHT LINE DOES TO EACH BOND at a set's frames
    (`engines/vibration-frames.md` § 4.1): ``atoms`` and ``elements`` each
    bond's two; ``length_ang`` its length at the relaxed geometry and
    ``zero_point_width_ang`` its own zero-point width (bonds,);
    ``change_ang``, ``first_order_ang`` and ``straight_line_stretch_ang``
    each bond's change at each frame, its first-order part and its
    straight-line stretch, never below zero (frames, bonds), Å --
    :func:`bond_stretches_of`'s; ``image_ang`` each bond's ``t_ab``, the
    translation of ``b``'s image it reaches (bonds, 3), zero inside the
    cell.  ``whose`` the motion in words (``mode 1``, ``the snapshots'
    modes``) and ``noun`` what a frame is called (``frame``, ``node``,
    each said by its one spelling, :func:`_point_words`): what :attr:`words`
    and :attr:`said` say.  ``snapshots`` where frame 0 is a snapshot set's
    reference and the rest its snapshots (§ 3.3): the sentence's count
    leaves the reference out and says snapshots."""
    atoms: Tuple[Tuple[int, int], ...]
    elements: Tuple[Tuple[str, str], ...]
    length_ang: np.ndarray = field(repr=False)
    zero_point_width_ang: np.ndarray = field(repr=False)
    change_ang: np.ndarray = field(repr=False)
    first_order_ang: np.ndarray = field(repr=False)
    straight_line_stretch_ang: np.ndarray = field(repr=False)
    image_ang: Optional[np.ndarray] = field(default=None, repr=False)
    whose: str = ""
    noun: str = "frame"
    snapshots: bool = False

    @property
    def _ratios(self) -> np.ndarray:
        """Each straight-line stretch over its bond's width (frames, bonds):
        infinite for a stretch of a bond of no width, 0 where both are
        none."""
        stretch = np.asarray(self.straight_line_stretch_ang, dtype=float)
        width = np.broadcast_to(self.zero_point_width_ang, stretch.shape)
        out = np.zeros_like(stretch)
        has = width > 0.0
        out[has] = stretch[has] / width[has]
        out[~has & (stretch > 0.0)] = np.inf
        return out

    def _across(self, bond: int) -> bool:
        """Whether bond ``bond`` reaches an image across the cell's
        boundary -- its translation whole lattice steps, zero inside."""
        return (self.image_ang is not None
                and bool(np.any(np.asarray(self.image_ang)[bond] != 0.0)))

    def _where(self, frame: int) -> str:
        """A frame or a node as every message names it, from 1
        (:func:`_point_words`)."""
        return _point_words(self.noun, frame,
                       self.straight_line_stretch_ang.shape[0])

    @property
    def largest(self) -> Optional[Tuple[int, int]]:
        """``(frame, bond)`` of the largest straight-line stretch against
        its bond's width -- a stretch of a bond of no width first, ties to
        the larger stretch, then the first frame; ``None`` with no bond or
        no frame."""
        if not self.atoms or not self.straight_line_stretch_ang.size:
            return None
        ratio = self._ratios.ravel()
        stretch = np.asarray(self.straight_line_stretch_ang,
                             dtype=float).ravel()
        top = np.lexsort((stretch, ratio))[-1]
        first = int(np.flatnonzero((ratio == ratio[top])
                                   & (stretch == stretch[top]))[0])
        f, b = np.unravel_index(first, self.straight_line_stretch_ang.shape)
        return int(f), int(b)

    @property
    def beyond(self) -> bool:
        """Whether the largest straight-line stretch exceeds its bond's
        zero-point width."""
        at = self.largest
        return at is not None and bool(self._ratios[at] > 1.0)

    @property
    def words(self) -> str:
        """The bond check's numbers in one line: the largest straight-line
        stretch, its bond, its frame and its bond's width
        (`engines/vibration-frames.md` § 4.1) -- always a stretch, never
        below zero; ``""`` with no bond."""
        at = self.largest
        if at is None:
            return ""
        f, b = at
        stretch = float(self.straight_line_stretch_ang[f, b])
        width = float(self.zero_point_width_ang[b])
        against = (f"{stretch / width:.2f} times that bond's zero-point "
                   f"width ({width:.4f} {_LENGTH_UNIT})" if width > 0.0 else
                   "a bond no mode moves to first order, of no zero-point "
                   "width")
        bond = _bond_words(self.atoms[b], self.elements[b], self._across(b))
        return (f"the straight-line move of {self.whose} stretches {bond} by "
                f"{stretch:.4f} {_LENGTH_UNIT} beyond its first-order change "
                f"at {self._where(f)}, {against}")

    @property
    def said(self) -> Tuple[str, ...]:
        """THE SENTENCE, where the largest straight-line stretch exceeds its
        bond's width (the user, 2026-11-27: "Numbers + a sentence") --
        said, never refused; ``()`` where nothing exceeds -- with how many of
        the set's frames pass a width (the person, 2026-12-24: *in 4 of 512
        snapshots*), a snapshot set's counted over its snapshots alone."""
        if not self.beyond:
            return ()
        width = float(self.zero_point_width_ang[self.largest[1]])
        rows = self._ratios[1:] if self.snapshots else self._ratios
        past = int(np.count_nonzero((rows > 1.0).any(axis=1)))
        total = rows.shape[0]
        counted = (f"{'snapshot' if self.snapshots else self.noun}"
                   f"{'' if total == 1 else 's'}")
        return (f"{self.words}: {'more than that width, so ' if width > 0.0 else ''}"
                f"the {self.noun}s leave the harmonic picture there, "
                f"in {past} of {total} {counted}",)

    @property
    def line(self) -> str:
        """The one line a holder says: the sentence where a straight-line
        stretch exceeds its width, else the numbers (:attr:`words`)."""
        return self.said[0] if self.said else self.words


# --------------------------------------------------------------------- #
#  A mode's own frames (`engines/vibration-frames.md` § 4)               #
# --------------------------------------------------------------------- #

#: A STATE'S OWN RULE'S NODES WHEN UNSAID -- three: the bell curve's
#: three frames at 0 and +-sqrt(3) sigma, exact to degree 5, five and seven
#: the check on them (`science/vibrational-averaging.md` § 5.1, § 5.3); the
#: doors offer it first (:data:`OFFERED_NODES`).
DEFAULT_NODES = 3
#: THE NODE COUNTS OFFERED -- the default first, five and seven the check on
#: it: the frame-set doors' (`frameset from-mode --nodes`, the page's
#: *Frames*) and the PySCF probe's (`probe_nodes`,
#: `engines/vibration-record.md` § 4), here beside the rule because the probe
#: travels with the job.
OFFERED_NODES = (DEFAULT_NODES, 5, 7)


@dataclass(frozen=True, eq=False)
class Frames:
    """A mode's own frames, standing for the set as written
    (`engines/vibration-frames.md` § 3.3, § 4): item ``i`` is frame ``i``,
    frame 0 the relaxed geometry -- an odd rule's middle node, at its
    weight, or, for an even rule, prepended at weight 0.  ``q_amu12_ang``
    each frame's coordinate along the mode (frames x 1), the rule's nodes
    in the order ``(0, +q1, -q1, +q2, -q2, ...)``; ``weights`` each frame's
    share of the average, summing to 1; ``exact_to_degree`` the polynomial
    degree the rule averages exactly; ``mode_distribution`` the mode's state
    the frames were made from (:class:`ModeDistribution`; ``None`` for a
    set read back without its vibration or its state); ``positions_ang``
    each frame's geometry, every atom at ``R + Q L`` (frames x atoms x 3);
    ``read_said`` what reading a written set back said of it
    (`vibration_frames.read_frame_set`), first in :attr:`said`;
    ``read_mode`` the mode a set read back without its vibration states it
    is of; and ``rows`` a set read back's rows as written -- the structure's
    own reader's (`frameset.FrameRows`), which the reader fills and this
    module only stores -- ``None`` on a set made in memory, written or not."""
    q_amu12_ang: np.ndarray
    weights: np.ndarray
    exact_to_degree: int
    mode_distribution: Optional["ModeDistribution"] = field(default=None,
                                                          repr=False)
    positions_ang: Optional[np.ndarray] = field(default=None, repr=False)
    read_said: Tuple[str, ...] = field(default=(), repr=False)
    read_mode: Optional[int] = field(default=None, repr=False)
    rows: Optional[Any] = field(default=None, repr=False)

    @property
    def mode_index_1based(self) -> np.ndarray:
        """The column's mode, ``(1,)`` -- the mode a set read back with no
        state for its mode states."""
        if self.mode_distribution is None:
            return np.array([0 if self.read_mode is None
                             else int(self.read_mode)])
        return np.array([int(self.mode_distribution.mode.index_1based)])

    @property
    def atom_moves_ang(self) -> Optional[np.ndarray]:
        """Each frame's every-atom move, ``Q L`` (frames x atoms x 3) -- the
        vibration's one rule (:meth:`Vibration._moves`); read back with no
        state for its mode, from the geometries as written, frame 0 the
        reference (as :attr:`Snapshots.atom_moves_ang`); ``None`` with
        neither."""
        if self.mode_distribution is None:
            if self.positions_ang is None:
                return None
            return _moves_from_geometries(self.positions_ang)
        return self.mode_distribution.mode._v._moves(self.mode_index_1based,
                                                     self.q_amu12_ang)

    @property
    def max_atom_displacement_ang(self) -> Optional[np.ndarray]:
        """Each frame's largest single-atom move, Å (frames,) -- from the
        geometries where the frames have no mode (a set read back without
        its vibration); ``None`` with neither."""
        return None if self._largest is None else self._largest[0]

    @property
    def max_atom_mode_index_1based(self) -> Optional[np.ndarray]:
        """The mode moving each frame's most-moved atom -- this set's one
        mode, 0 for a frame that moves nothing (frame 0) (frames,)."""
        return None if self._largest is None else self._largest[1]

    @property
    def _largest(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self.mode_distribution is not None:
            return _largest_moves(self.mode_distribution.mode._v,
                                  self.mode_index_1based, self.q_amu12_ang)
        return _largest_of_geometries(self.positions_ang,
                                      self.mode_index_1based)

    @property
    def bond_stretches(self) -> Optional["BondStretches"]:
        """What the frames' straight line does to each bond
        (`engines/vibration-frames.md` § 4.1): each bond's change at each
        frame, its first-order part and its straight-line stretch, against
        its zero-point width -- ``None`` for frames with no mode, or of a
        vibration that states no bonds."""
        d = self.mode_distribution
        if d is None or d.mode.vibration is None or d.mode.vibration.bonds \
                is None:
            return None
        k = int(d.mode.index_1based)
        return d.mode.vibration._bond_stretches(
            self.mode_index_1based, self.q_amu12_ang, whose=f"mode {k}",
            noun="frame")

    @property
    def outermost_words(self) -> Optional[str]:
        """THE OUTERMOST FRAMES' MOVE IN WORDS (`engines/vibration-frames.md`
        § 4): the largest single-atom move over the frames, the frame and its
        coordinate -- *the outermost frames move an atom by at most 0.0575 Å
        (frame 2 of 3, q = +0.2147 amu½·Å)* -- the check a person reads
        against a bond length; ``None`` for frames with no move known.  Said
        in :attr:`said`, and served for each frame count by the motion
        toolkit's readout (`vibration_frames.readout`)."""
        largest = self.max_atom_displacement_ang
        if largest is None or not len(largest):
            return None
        i = int(np.argmax(largest))
        return (f"the outermost frames move an atom by at most "
                f"{largest[i]:.4f} {_LENGTH_UNIT} "
                f"({frame_words(i, len(largest))}, q = "
                f"{self.q_amu12_ang[i, 0]:+.4f} {_Q_UNIT})")

    @property
    def said(self) -> Tuple[str, ...]:
        """What the frames say (`engines/vibration-frames.md` § 4, § 4.1):
        what reading them back said, the outermost frames' move
        (:attr:`outermost_words`) and the bond check's line, the sentence
        where a straight-line stretch exceeds its bond's zero-point
        width."""
        outermost = self.outermost_words
        if outermost is None:
            return tuple(self.read_said)
        bonds = self.bond_stretches
        return (*self.read_said, outermost,
                *(() if bonds is None or not bonds.words else (bonds.line,)))


def _moves_from_geometries(positions_ang) -> np.ndarray:
    """Each frame's every-atom move from frame 0, from the geometries as
    written (frames x atoms x 3) -- a set read back without its vibration,
    frame 0 its reference: the one rule :attr:`Frames.atom_moves_ang`,
    :attr:`Snapshots.atom_moves_ang` and their largest moves take there."""
    p = np.asarray(positions_ang, dtype=float)
    return p - p[:1]


def _largest_of_geometries(positions_ang, numbers
                           ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Each frame's largest single-atom move from frame 0, from the
    geometries alone -- a set read back without its vibration -- and the
    mode moving it: the set's one mode, or 0 where the modes are not known
    or the frame moves nothing; ``None`` with no geometries."""
    if positions_ang is None:
        return None
    largest = np.linalg.norm(_moves_from_geometries(positions_ang),
                             axis=-1).max(axis=1)
    one = int(numbers[0]) if len(numbers) == 1 else 0
    return largest, np.where(largest > 0.0, one, 0)


def _largest_moves(vibration: "Vibration", numbers, q_amu12_ang
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Each frame's largest single-atom move, and the mode moving that atom
    most, ``|Q_k| |L_k,A|`` at it -- 0 for a frame that moves nothing; one
    rule for a mode's frames and for snapshots."""
    q = np.atleast_2d(np.asarray(q_amu12_ang, dtype=float))
    lengths = np.linalg.norm(vibration._moves(numbers, q), axis=-1)
    largest = lengths.max(axis=1)
    atom = lengths.argmax(axis=1)
    rows = np.linalg.norm(vibration._rows(numbers), axis=-1)   # modes x atoms
    mover = np.asarray(numbers)[(np.abs(q) * rows[:, atom].T).argmax(axis=1)]
    return largest, np.where(largest > 0.0, mover, 0)


def _symmetric_ordered(nodes, weights) -> Tuple[np.ndarray, np.ndarray]:
    """An even density's rule made exactly symmetric and put in the set's
    order (`engines/vibration-frames.md` § 4): an odd rule's middle node 0
    exactly; each pair ``+/-(x_+ - x_-)/2`` with the pair's two weights
    averaged; then ``(0, +q1, -q1, +q2, -q2, ...)``, nearest first, its
    positive side first -- an even rule's frame 0, the relaxed geometry,
    prepended at weight 0."""
    order = np.argsort(np.asarray(nodes, dtype=float))
    x = np.asarray(nodes, dtype=float)[order]
    w = np.asarray(weights, dtype=float)[order]
    m = len(x)
    q_out: List[float] = [0.0]
    w_out: List[float] = [float(w[m // 2]) if m % 2 else 0.0]
    for i in range(m // 2 - 1, -1, -1):     # the pair nearest first
        lo, hi = i, m - 1 - i
        q = (x[hi] - x[lo]) / 2.0
        pw = (w[hi] + w[lo]) / 2.0
        q_out += [q, -q]
        w_out += [pw, pw]
    return np.array(q_out), np.array(w_out)


def _rule_of(distribution: Distribution, nodes: int
             ) -> Tuple[np.ndarray, np.ndarray, int]:
    """A distribution's own ``nodes``-point Gauss rule
    (`Distribution.gauss_rule`) made exactly symmetric and put in the set's
    order (:func:`_symmetric_ordered`), and the degree it is exact to -- the
    one rule a mode's own frames and the probe's nodes are made by; the
    degree `distribution.rule_degree`'s."""
    m = whole_number(nodes, "nodes", 1)
    x, w = distribution.gauss_rule(m)
    q, weights = _symmetric_ordered(x, w)
    return q, weights, rule_degree(m)


def _point_words(noun: str, index: int, count: int) -> str:
    """A frame or a node as every message names it, from 1: ``frame 2 of
    3`` -- `structure.frame_words`, the one spelling of a frame in a message
    (`model/atom-index.md` § 1, *Frames*) -- or ``node 3 of 3``
    (:func:`node_words`), ``noun`` saying which."""
    return (node_words(index, count) if noun == "node"
            else frame_words(index, count))


def weights_of_frames(distribution: Distribution, q_amu12_ang,
                      written=None, *, noun: str = "frame") -> PointWeights:
    """THE WEIGHTS OF FRAMES PLACED ELSEWHERE, AND WHAT A FRAME SET SAYS OF
    THEM (`engines/vibration-frames.md` § 7; science § 5.4) -- the one rule
    a mode's state's :meth:`ModeDistribution.weights_at`, a set's rows
    (`vibration_frames.weights_for_set`) and the probe re-weighted
    (:meth:`Probe.at`) ask: ``distribution`` a state's in amu½·Å, the
    frames at ``q_amu12_ang``, ``written`` the weights they were written
    with, ``noun`` what its words call them -- ``"frame"``, or the probe's
    ``"node"``.  The numbers are the distribution's own
    (`Distribution.weights_at`: the solve, the degree reproduced, whether the
    frames are its own rule, the share beyond them); the words are the
    frames' -- for frames placed for another motion the share beyond and,
    for three frames, that they are blind to the state's shape (for fewer,
    their degree); a weight below zero, past rounding, for any frames, named
    from 1 -- said, never refused.  No frame, and two frames at one
    position -- no weights separating them -- are refused by name, the
    distribution's one check in these words (`distribution.points_weights`),
    and before them a frame whose coordinate is no finite number
    (`distribution._checked_points`)."""
    q = _checked_points(q_amu12_ang, noun)
    m = q.shape[0]
    found = distribution.weights_at(
        q, written, noun=noun,
        coincident=lambda i, j: (f"{_point_words(noun, i, m)} and "
                                 f"{_point_words(noun, j, m)} sit at one "
                                 f"position, q = {q[i]:g} {_Q_UNIT}"))
    said: List[str] = []
    # THE STATE'S OWN RULE is no re-weighting to another motion: science
    # § 5.4's items 1 and 2 (the share beyond, the blindness) are not said of
    # it; a weight below zero, item 3, is said of any frames.
    if not found.own and found.beyond > 0.0:
        said.append(f"{100.0 * found.beyond:.3g} % of the state's motion lies "
                    f"beyond the outermost {noun}s (q from {q.min():+.4g} to "
                    f"{q.max():+.4g} {_Q_UNIT}), averaged by values the "
                    f"{noun}s never computed")
    if not found.own and m == 3:
        said.append(f"three {noun}s carry only the curvature: up to it every "
                    f"state of one spread agrees, so the re-averaged number "
                    f"is blind to the state's shape")
    elif not found.own and m < 3:
        said.append(f"{f'one {noun} is' if m == 1 else f'two {noun}s are'} "
                    f"exact only to degree {found.exact_to_degree}")
    for i in found.below_zero:
        said.append(f"{_point_words(noun, i, m)}'s weight is "
                    f"{found.weights[i]:.4g}, below zero: the {noun}s do not "
                    f"suit the state's shape well")
    return replace(found, said=tuple(said))


# --------------------------------------------------------------------- #
#  A chain or a distribution bound to a mode (§ 2)                       #
# --------------------------------------------------------------------- #

#: WHERE A MODE'S STATE'S TEMPERATURE CAME FROM (`engines/vibration-record.md`
#: § 9, item 6, `engines/vibration-frames.md` § 2's table): given by its chain,
#: or an open start's taken from the vibration record, the motion, or a frame
#: set's rows (`vibration_frames.weights_for_set`).
GIVEN, THE_RECORDS, THE_MOTIONS, THE_SETS = (
    "given", "the record's", "the motion's", "the set's")

#: WHAT HOLDS EACH TEMPERATURE TAKEN, as its refusal names it when it states
#: none -- a state's own record (a probe's, a set's state) for a source
#: that is none of these: an open start written there with no temperature.
_HOLDERS = {THE_RECORDS: "the record", THE_MOTIONS: "the motion",
            THE_SETS: "the set"}
_OWN_RECORD = "the state's record"


def _placed(oscillator: Oscillator, zero_point_amplitude: float,
            chain_or_distribution: Any, temperature_k: Optional[float],
            source: Optional[str]):
    """A CHAIN OR A DISTRIBUTION ON AN OSCILLATOR, IN THE MODE'S UNIT --
    `engines/vibration-frames.md` § 2's binding, without the molecule: the
    one rule :meth:`Mode.bind` and a set's rows
    (`vibration_frames.weights_for_set`) ask.  A chain is placed on
    ``oscillator`` (`oscillator_state.Chain.on`), an open start taking
    ``temperature_k`` -- its caller's, from ``source`` -- refused by name
    where that is none, and its distribution taken by
    `distribution.of_state`; a distribution given is taken as it is, in
    ``x``, and kept as given; either put in ``Q = Q_zp x``
    (`Distribution.scaled`).  Returns ``(chain, state, given, distribution
    of Q, temperature_k, temperature_from)`` -- the chain and state ``None``
    for a distribution given, ``given`` ``None`` for a chain, the temperature
    the start's.  Refused by name: anything but a chain or a distribution."""
    if isinstance(chain_or_distribution, Chain):
        chain = chain_or_distribution
        taken = chain.temperature_open
        if taken and temperature_k is None:
            raise ValueError(f"name a temperature: "
                             f"{_HOLDERS.get(source, _OWN_RECORD)} states "
                             f"none")
        state = chain.on(oscillator,
                         temperature_k=temperature_k if taken else None)
        t = state.temperature_k
        where = None if t is None else (source if taken else GIVEN)
        return (chain, state, None,
                of_state(state).scaled(zero_point_amplitude), t, where)
    if isinstance(chain_or_distribution, Distribution):
        given = chain_or_distribution
        return (None, None, given, given.scaled(zero_point_amplitude), None,
                None)
    raise ValueError(f"a mode is bound to a chain (states.thermal(...), "
                     f"states.level(n), …) or a distribution (dist.Gaussian("
                     f"...), dist.LevelList(...), …); got "
                     f"{type(chain_or_distribution).__name__}")


def _bound_words(state: Optional[OscillatorState],
                 given: Optional[Distribution],
                 temperature_from: Optional[str]) -> str:
    """A mode's state in words (`engines/vibration-frames.md` § 2): the
    chain's steps, a temperature taken said right after the start's
    temperature (`OscillatorState.words_with_source`; *thermal at 300 K
    (0.621 mean quanta), the record's temperature*, *the classical bell
    curve at 300 K, the motion's temperature, no zero-point motion*), or a
    distribution given, in its own words as given, said as the person's."""
    if state is None:
        return f"{given.words} -- the person's own distribution of x = Q / Q_zp"
    return state.words_with_source(
        temperature_from if temperature_from != GIVEN else None)


@dataclass(frozen=True, eq=False)
class ModeDistribution:
    """A CHAIN OR A DISTRIBUTION BOUND TO A MODE (`engines/vibration-frames.md`
    § 2; :meth:`Mode.bind`): ``mode`` the mode; ``state`` the chain placed
    on the mode's oscillator (an `oscillator_state.OscillatorState`) and
    ``chain`` the chain as given -- both ``None`` for a distribution given;
    ``given`` a distribution given, in ``x = Q / Q_zp``, as given -- what
    its words and record read (``None`` for a chain); ``distribution`` its
    distribution of ``Q`` in amu½·Å, the one in ``x`` scaled by
    ``Q_zp`` -- a `distribution.Scaled`, flattened: for a distribution
    given already scaled, its own base and the scales multiplied, so
    ``given``, not ``distribution.base``, is what was given;
    ``temperature_k`` the temperature of the state's start and
    ``temperature_from`` where it came from (:data:`GIVEN`,
    :data:`THE_RECORDS`, :data:`THE_MOTIONS`), ``None`` for a start of
    none.  The molecule adds what needs the mode: its draws,
    its frames as geometries, the weights of frames placed elsewhere, each
    atom's move, its record."""
    mode: "Mode" = field(repr=False)
    distribution: Distribution
    state: Optional[OscillatorState] = field(default=None, repr=False)
    chain: Optional[Chain] = field(default=None, repr=False)
    given: Optional[Distribution] = field(default=None, repr=False)
    temperature_k: Optional[float] = None
    temperature_from: Optional[str] = None

    @property
    def spread_amu12_ang(self) -> float:
        """``sqrt(<Q^2>)``, the r.m.s. coordinate, amu½·Å."""
        return math.sqrt(self.distribution.moment(2))

    @property
    def mean_quanta(self) -> Optional[float]:
        """The state's mean number of quanta (`OscillatorState.mean_quanta`);
        ``None`` for a classical state or a distribution given."""
        return None if self.state is None else self.state.mean_quanta

    @property
    def words(self) -> str:
        """The mode's state in words (:func:`_bound_words`)."""
        return _bound_words(self.state, self.given, self.temperature_from)

    @property
    def atom_rms_ang(self) -> np.ndarray:
        """Each atom's r.m.s. move in the state, Å: the spread times its
        row's length, ``sqrt(<Q^2>) |L_A|`` -- 0 for a held atom (§ 2b.2)."""
        return self.spread_amu12_ang * _row_lengths(
            self.mode.eigenvector_canonical_over_atoms_per_amu12)

    def draw(self, size: int, *, seed: int, start: int = 0) -> np.ndarray:
        """``size`` coordinates drawn from the state, amu½·Å -- draws
        ``start`` ... ``start + size - 1`` of the mode's own stream of
        ``seed``, ``(seed, mode, 0)`` (`sampling.normal_stream`; § 3.3),
        each the distribution's draw of one standard normal number, so
        ``-z`` gives ``-Q`` exactly."""
        size = whole_number(size, "size", 0)
        seed = _checked_seed(seed)
        start = whole_number(start, "start", 0)
        z = normal_stream((seed, int(self.mode.index_1based), 0), size, start)
        return np.asarray(self.distribution.draw(z), dtype=float)

    def _rule(self, nodes: int) -> Tuple[np.ndarray, np.ndarray, int]:
        """The state's own ``nodes``-point rule in the set's order
        (:func:`_rule_of`) and the degree it is exact to."""
        return _rule_of(self.distribution, nodes)

    def frames(self, nodes: int = DEFAULT_NODES) -> Frames:
        """The mode's own frames (`engines/vibration-frames.md` § 4): the
        Gauss rule of the state's own distribution
        (`Distribution.gauss_rule`), exact for a response polynomial to
        degree ``2 nodes - 1``, exactly symmetric, in the order ``(0, +q1,
        -q1, ...)``, an even rule's frame 0 prepended at weight 0 -- each
        frame's geometry every atom at ``R + Q L``, frame 0 the relaxed one
        exactly."""
        q, weights, degree = self._rule(nodes)
        positions = np.stack([self.mode.displaced(float(x)) for x in q])
        return Frames(q[:, None], weights, degree, mode_distribution=self,
                      positions_ang=positions)

    def weights_at(self, q_amu12_ang, *, written=None) -> PointWeights:
        """The weights of frames at ``q_amu12_ang`` for this state, and what
        is said of them (:func:`weights_of_frames`)."""
        return weights_of_frames(self.distribution, q_amu12_ang, written)

    def outermost_move(self, nodes: int = DEFAULT_NODES) -> float:
        """THE OUTERMOST MOVE for the state's ``nodes``-point rule, in
        Angstrom (`engines/vibration-frames.md` § 4, § 5.1's
        ``max_displacement_ang``): the largest single atom's move at the
        outermost frames, ``|q_out| max_A |L_A|`` (:func:`outermost_move_ang`,
        at the rule's nodes) -- what a set's row, the page's readout and
        ``postprocess.outermost_move`` ask."""
        q, _, _ = self._rule(nodes)
        return outermost_move_ang(
            q, self.mode.eigenvector_canonical_over_atoms_per_amu12)

    def to_record(self) -> Dict[str, Any]:
        """WHAT A FRAME SET RECORDS OF IT, to bind it again when read back
        (`engines/vibration-frames.md` § 5): a chain's steps as given and the
        temperature its start took -- ``{"chain", "temperature_k",
        "temperature_from"}`` -- or a distribution's family and numbers,
        ``{"distribution"}``; one of a person's own class refused by name
        (`Distribution.to_record`)."""
        if self.chain is not None:
            return {"chain": self.chain.to_record(),
                    "temperature_k": self.temperature_k,
                    "temperature_from": self.temperature_from}
        return {"distribution": self.given.to_record()}


# --------------------------------------------------------------------- #
#  The probe, at the frame rule's nodes                                 #
#  (`engines/vibration-record.md` § 4)                                  #
# --------------------------------------------------------------------- #

#: THE PROBE RECORD'S DERIVED VALUES -- each written beside what it comes
#: from by :func:`probe_derivations` and checked on read (`spectra.derived`,
#: `engines/vibration.md` § 6.6, `engines/vibration-record.md` § 4).
PROBE_DERIVED_KEYS = ("q_amu12_ang", "weights", "average_eh", "shift_eh",
                      "marks")

#: AN ORBITAL'S MARKS, the first that holds taken
#: (`engines/vibration-record.md` § 4): within the SCF's noise of a neighbour
#: at the equilibrium; another orbital's partner at some node; its two outer
#: sides apart by no more than the noise.  The rule is part of the file's
#: definition, as the activity class's is.
DEGENERATE, REORDERED, NOISE = "degenerate", "reordered", "noise"


def probe_state(temperature_k: float) -> Dict[str, Any]:
    """THE PROBE'S STATE as its record states it (`engines/vibration-record.md`
    § 4): the thermal state at ``temperature_k`` (0 K and up), in the shape a
    bound state's record has (:meth:`ModeDistribution.to_record`) -- its
    chain's steps, the temperature, given."""
    t = checked_temperature_k(temperature_k)
    return {"chain": thermal(temperature_k=t).to_record(),
            "temperature_k": t, "temperature_from": GIVEN}


def _probe_distribution(frequency_cm1: float,
                        state: Mapping[str, Any]) -> Distribution:
    """The distribution of ``Q`` (amu½·Å) of the probe's ``state``
    (:func:`probe_state`'s shape) on the oscillator of the frequency's
    magnitude -- an imaginary mode's at the width ``|omega|`` gives -- by
    the one binding (:func:`_placed`)."""
    nu = abs(float(frequency_cm1))
    chain = Chain.from_record(state["chain"])
    placed = _placed(Oscillator(nu), zero_point_amplitude_amu12_ang(nu, False),
                     chain, state.get("temperature_k"), GIVEN)
    return placed[3]


def probe_rule(frequency_cm1: float, state: Mapping[str, Any],
               nodes: int) -> Tuple[np.ndarray, np.ndarray]:
    """THE PROBE'S NODES AND WEIGHTS (`engines/vibration-record.md` § 4): the
    Gauss rule of the probe's ``state`` on the mode's oscillator
    (:func:`_probe_distribution`), ``nodes`` of them, exactly symmetric in the
    set's order ``(0, +q1, -q1, ...)`` -- a mode's own frames' rule
    (:func:`_rule_of`): ``(q, weights)``, ``q`` in amu½·Å."""
    q, weights, _ = _rule_of(_probe_distribution(frequency_cm1, state), nodes)
    return q, weights


def probe_average(weights, mo_energies) -> Tuple[List[Optional[float]],
                                                 List[Optional[float]]]:
    """EACH ORBITAL'S AVERAGE OVER THE STATE AND ITS SHIFT
    (`engines/vibration-record.md` § 4): ``sum_j w_j eps_j`` over the nodes,
    and that less node 0's -- for each orbital of the window, ``None`` where a
    node states no energy for it (a node whose SCF failed states none)."""
    rows = list(mo_energies)
    w = np.asarray(weights, dtype=float)
    average: List[Optional[float]] = []
    shift: List[Optional[float]] = []
    for i in range(len(rows[0])):
        column = [None if row is None else row[i] for row in rows]
        if any(e is None for e in column):
            average.append(None)
            shift.append(None)
            continue
        mean = float(np.dot(w, np.asarray(column, dtype=float)))
        average.append(mean)
        shift.append(mean - float(column[0]))
    return average, shift


def probe_marks(mo_energies, orbital_match, noise: float
                ) -> List[Optional[str]]:
    """EACH ORBITAL'S MARK (`engines/vibration-record.md` § 4), the first that
    holds: :data:`DEGENERATE` -- at the equilibrium (node 0) within ``noise``
    of a neighbour in the window; :data:`REORDERED` -- at a node whose SCF
    converged its partner (``orbital_match``) is not itself; :data:`NOISE`
    -- its two outer nodes' energies apart by no more than ``noise``; else
    ``None``.  ``noise`` the SCF's orbital-gradient tolerance."""
    rows = list(mo_energies)
    matches = list(orbital_match)
    noise = float(noise)
    equilibrium = rows[0]
    n = len(equilibrium)
    outer = (rows[-2], rows[-1]) if len(rows) >= 3 else (None, None)
    marks: List[Optional[str]] = []
    for i in range(n):
        e0 = equilibrium[i]
        beside = [equilibrium[k] for k in (i - 1, i + 1)
                  if 0 <= k < n and equilibrium[k] is not None]
        if e0 is not None and any(abs(float(e0) - float(e)) <= noise
                                  for e in beside):
            marks.append(DEGENERATE)
        elif any(row is not None and row[i] != i for row in matches[1:]):
            marks.append(REORDERED)
        elif (outer[0] is not None and outer[1] is not None
              and outer[0][i] is not None and outer[1][i] is not None
              and abs(float(outer[0][i]) - float(outer[1][i])) <= noise):
            marks.append(NOISE)
        else:
            marks.append(None)
    return marks


def probe_derivations(frequency_cm1: float, block: Mapping[str, Any]
                      ) -> Dict[str, Any]:
    """THE PROBE RECORD'S DERIVED VALUES (:data:`PROBE_DERIVED_KEYS`), from
    what the block states -- its state, its node count (one SCF energy a
    node), its node energies, matches and orbital-gradient tolerance -- and
    the mode's frequency: what the writer states beside them and the reader
    checks (`spectra.derived`)."""
    q, weights = probe_rule(frequency_cm1, block["state"],
                            len(block["scf_energies_eh"]))
    average, shift = probe_average(weights, block["mo_energies_eh"])
    return {"q_amu12_ang": [float(x) for x in q],
            "weights": [float(x) for x in weights],
            "average_eh": average, "shift_eh": shift,
            "marks": probe_marks(block["mo_energies_eh"],
                                 block["orbital_match"],
                                 block["scf_conv_tol_grad"])}


def node_words(node: int, n_nodes: int) -> str:
    """A NODE AS A MESSAGE SAYS IT, from 1: ``node 3 of 3`` -- ``node`` the
    node's place from 0 -- the one spelling the probe's views say
    (:attr:`Probe.said`) and the PySCF script prints (`engines/vibration.md`
    § 4.8)."""
    return f"node {int(node) + 1} of {int(n_nodes)}"


def imaginary_probe_words(index_1based: int, frequency_cm1: float) -> str:
    """WHAT A PROBE OF AN IMAGINARY MODE IS, in one sentence -- ``mode 7 is
    imaginary (-85.3 cm⁻¹): probed at the width its magnitude gives, with
    no coupling, Huang-Rhys factor or harmonicity`` -- the one wording the
    probe's views say (:attr:`Probe.said`) and the PySCF script prints
    (`engines/vibration.md` § 4.8, `engines/vibration-record.md` § 4)."""
    return (f"mode {index_1based} is imaginary ({frequency_cm1:.1f} "
            f"{_WAVENUMBER_UNIT}): probed at the width its magnitude gives, "
            f"with no coupling, Huang-Rhys factor or harmonicity")


@dataclass(frozen=True, eq=False)
class Probe:
    """A PROBED MODE'S PROBE (`engines/vibration-record.md` § 4; ``m.probe``,
    `engines/vibration-record.md` § 6): ``mode`` the mode, ``record`` its
    result's block as the reader read it -- the state, the nodes and weights,
    the energies and matches at each node, the average and shift the weights
    give, the marks, the tolerances -- ``weights`` the weights in hand, the
    record's or re-weighted (:meth:`at`), ``temperature_k`` theirs,
    ``reweighted`` what re-weighting said.  Each number is a view, computed
    here: per orbital of the window a list, ``None`` where
    `engines/vibration-record.md` § 4 says so -- a node that failed, a mark
    (the average and shift too beside `degenerate` or `reordered`, which the
    record keeps), an imaginary mode."""
    mode: "Mode" = field(repr=False)
    record: Mapping[str, Any] = field(repr=False)
    weights: np.ndarray = field(repr=False)
    temperature_k: Optional[float] = None
    reweighted: Tuple[str, ...] = field(default=(), repr=False)

    @classmethod
    def of(cls, mode: "Mode", record: Mapping[str, Any]) -> "Probe":
        """The probe of ``mode`` its result's ``record`` states, at the
        record's own weights and temperature."""
        return cls(mode, dict(record),
                   np.asarray(record["weights"], dtype=float),
                   record["state"].get("temperature_k"))

    # ---- the record's own values -----------------------------------------
    @property
    def state(self) -> Mapping[str, Any]:
        return self.record["state"]

    @property
    def q_amu12_ang(self) -> List[float]:
        return list(self.record["q_amu12_ang"])

    @property
    def mo_energies_eh(self) -> List[Optional[List[Optional[float]]]]:
        return list(self.record["mo_energies_eh"])

    @property
    def scf_energies_eh(self) -> List[Optional[float]]:
        return list(self.record["scf_energies_eh"])

    @property
    def orbital_match(self) -> List[Optional[List[Optional[int]]]]:
        return list(self.record["orbital_match"])

    @property
    def homo_index_in_window(self) -> int:
        return int(self.record["homo_index_in_window"])

    @property
    def marks(self) -> List[Optional[str]]:
        return list(self.record["marks"])

    @property
    def scf_conv_tol(self) -> float:
        return float(self.record["scf_conv_tol"])

    @property
    def scf_conv_tol_grad(self) -> float:
        return float(self.record["scf_conv_tol_grad"])

    # ---- what the views stand on ------------------------------------------
    @property
    def _frequency(self) -> float:
        """The magnitude of the frequency the nodes are of -- the result's
        own (:attr:`Mode.result_frequency_cm1` where scaled)."""
        return abs(float(self.mode._result_frequency))

    @property
    def _quantum_eh(self) -> float:
        """``hbar omega`` at :attr:`_frequency`, in Eh -- the Huang-Rhys
        factor's and the harmonicity's."""
        return self._frequency / HARTREE_CM1

    @property
    def _imaginary(self) -> bool:
        # THE RESULT'S OWN FREQUENCY, by the one rule: a mode set at another
        # frequency is no longer flagged (:meth:`Mode.with_frequency`).
        return (bool(self.mode.has_imag)
                or is_imaginary(self.mode._result_frequency))

    @property
    def _failed(self) -> List[int]:
        return [j for j, e in enumerate(self.scf_energies_eh) if e is None]

    @property
    def _q(self) -> np.ndarray:
        return np.asarray(self.q_amu12_ang, dtype=float)

    @property
    def _window(self) -> int:
        return len(self.mo_energies_eh[0])

    def _per_orbital(self, value, *, unmarked: Tuple[Optional[str], ...]
                     ) -> List[Optional[float]]:
        """``value(i)`` for each orbital of the window, ``None`` where a node
        failed or the orbital's mark is not one of ``unmarked``."""
        if self._failed:
            return [None] * self._window
        marks = self.marks
        return [value(i) if marks[i] in unmarked else None
                for i in range(self._window)]

    def _outer(self, i: int) -> Tuple[float, float, float]:
        """Orbital ``i``'s energy at the two outer nodes and at node 0."""
        rows = self.mo_energies_eh
        return float(rows[-2][i]), float(rows[-1][i]), float(rows[0][i])

    # ---- the levels' average and shift at the weights in hand -------------
    def _one_level(self, values) -> List[Optional[float]]:
        """``values`` per orbital, blank beside `degenerate` or `reordered`:
        the window's energies there are not one level's across the nodes
        (`engines/vibration-record.md` § 4; the user, 2026-11-27: *"Blank in
        views, keep record"* -- :attr:`record` keeps what the weights give)."""
        return [None if mark in (DEGENERATE, REORDERED) else value
                for value, mark in zip(values, self.marks)]

    @property
    def average_eh(self) -> List[Optional[float]]:
        """Each orbital's average over the state, ``sum_j w_j eps_j``, at the
        weights in hand (:func:`probe_average`) -- blank beside
        `degenerate` or `reordered`."""
        return self._one_level(probe_average(self.weights,
                                             self.mo_energies_eh)[0])

    @property
    def shift_eh(self) -> List[Optional[float]]:
        """Each orbital's average less its equilibrium energy -- blank
        beside `degenerate` or `reordered`."""
        return self._one_level(probe_average(self.weights,
                                             self.mo_energies_eh)[1])

    # ---- the views across the nodes ---------------------------------------
    @property
    def slope_eh_per_amu12_ang(self) -> List[Optional[float]]:
        """Each orbital's slope, the state's regression ``sum_j w_j eps_j
        Q_j / sum_j w_j Q_j^2`` -- three nodes ``(eps+ - eps-) / 2 Q+`` --
        Eh/(amu½·Å); ``None`` beside ``degenerate`` or ``reordered``."""
        q, w = self._q, self.weights
        spread = float(np.dot(w, q * q))
        if len(q) < 2 or spread == 0.0:
            return [None] * self._window
        rows = self.mo_energies_eh
        return self._per_orbital(
            lambda i: float(np.dot(w, q * np.asarray(
                [row[i] for row in rows], dtype=float))) / spread,
            unmarked=(None, NOISE))

    @property
    def coupling_eh(self) -> List[Optional[float]]:
        """``g = slope Q_zp``, Eh, per orbital; ``None`` for an imaginary
        mode, which has no zero-point amplitude."""
        q_zp = zero_point_amplitude_amu12_ang(self._frequency, False)
        return [None if s is None or self._imaginary else s * q_zp
                for s in self.slope_eh_per_amu12_ang]

    @property
    def huang_rhys(self) -> List[Optional[float]]:
        """``S = (g / hbar omega)^2`` per orbital; ``None`` for an imaginary
        mode."""
        return [None if g is None else (g / self._quantum_eh) ** 2
                for g in self.coupling_eh]

    @property
    def even_share(self) -> List[Optional[float]]:
        """The even part's share, ``|eps+ + eps- - 2 eps0| / |eps+ - eps-|``
        at the outer pair, per orbital; ``None`` beside any mark -- under
        ``noise`` the two sides do not differ beyond the SCF's noise."""
        if len(self._q) < 3:
            return [None] * self._window

        def share(i):
            plus, minus, zero = self._outer(i)
            return abs(plus + minus - 2.0 * zero) / abs(plus - minus)
        return self._per_orbital(share, unmarked=(None,))

    @property
    def noise_ratio(self) -> List[Optional[float]]:
        """``|eps+ - eps-|`` at the outer pair over the SCF's orbital-
        gradient tolerance, per orbital; ``None`` where a node failed."""
        if len(self._q) < 3 or self._failed:
            return [None] * self._window
        tol = self.scf_conv_tol_grad
        return [abs(self._outer(i)[0] - self._outer(i)[1]) / tol
                for i in range(self._window)]

    @property
    def harmonicity(self) -> Optional[float]:
        """``(sum_j w_j E_j - E_0) / (omega^2 <Q^2> / 2)``, ``<Q^2> = sum_j w_j
        Q_j^2`` and ``omega^2 / 2 = hbar omega / 4 Q_zp^2`` -- 1 for a
        harmonic mode; ``None`` for an imaginary mode or where a node
        failed."""
        if self._imaginary or self._failed or len(self._q) < 2:
            return None
        e = np.asarray(self.scf_energies_eh, dtype=float)
        q, w = self._q, self.weights
        q_zp = zero_point_amplitude_amu12_ang(self._frequency, False)
        harmonic = self._quantum_eh * float(np.dot(w, q * q)) \
            / (4.0 * q_zp * q_zp)
        return (float(np.dot(w, e)) - float(e[0])) / harmonic

    @property
    def largest_move_ang(self) -> float:
        """The largest single atom's move at the outer nodes, Å -- the
        outermost move's one formula, ``|q_out| max_A |L_A|``
        (:func:`outermost_move_ang`)."""
        return outermost_move_ang(
            self._q, self.mode.eigenvector_canonical_over_atoms_per_amu12)

    @property
    def gap_eh(self) -> Optional[float]:
        """The equilibrium's LUMO less its HOMO, Eh; ``None`` where the
        window holds no LUMO."""
        h, eq = self.homo_index_in_window, self.mo_energies_eh[0]
        if h + 1 >= len(eq) or eq[h] is None or eq[h + 1] is None:
            return None
        return float(eq[h + 1]) - float(eq[h])

    @property
    def gap_shift_eh(self) -> Optional[float]:
        """The gap's shift over the state, the LUMO's less the HOMO's --
        blank beside a `degenerate` or `reordered` HOMO or LUMO
        (:attr:`shift_eh`)."""
        h, shift = self.homo_index_in_window, self.shift_eh
        if h + 1 >= len(shift) or shift[h] is None or shift[h + 1] is None:
            return None
        return float(shift[h + 1]) - float(shift[h])

    @property
    def bond_stretches(self) -> Optional["BondStretches"]:
        """What the nodes' straight line does to each bond
        (`engines/vibration-record.md` § 4; `engines/vibration-frames.md`
        § 4.1): each bond's change at each node, its first-order part and its
        straight-line stretch, against its zero-point width -- ``None`` for a
        mode of a vibration that states no bonds."""
        v = self.mode.vibration
        if v is None or v.bonds is None:
            return None
        k = int(self.mode.index_1based)
        return v._bond_stretches([k], self._q[:, None], whose=f"mode {k}",
                                 noun="node")

    @property
    def outer_straight_line_stretch_ang(self) -> Optional[List[float]]:
        """Each bond's straight-line stretch at the outermost pair of nodes,
        the larger of the two, Å -- never below zero (:func:`bond_stretches_of`)
        -- ``None`` where :attr:`bond_stretches` is."""
        bonds = self.bond_stretches
        if bonds is None:
            return None
        q = np.abs(self._q)
        outer = bonds.straight_line_stretch_ang[q == q.max()]
        return [float(x) for x in outer.max(axis=0)]

    @property
    def said(self) -> Tuple[str, ...]:
        """What is said of the numbers: an imaginary mode, a node whose SCF
        failed, what re-weighting said, the largest move at the outer
        nodes, and the bond check's line -- the sentence where a node's
        straight-line stretch exceeds its bond's zero-point width."""
        out: List[str] = []
        if self._imaginary:
            out.append(imaginary_probe_words(self.mode.index_1based,
                                             self.mode._result_frequency))
        n = len(self._q)
        for j in self._failed:
            out.append(f"{node_words(j, n)} (q = {self._q[j]:+.4f} "
                       f"{_Q_UNIT}): its SCF failed (did not converge, or "
                       f"stopped) -- no number "
                       f"across the nodes")
        out.extend(self.reweighted)
        out.append(outer_nodes_words(self.largest_move_ang))
        bonds = self.bond_stretches
        if bonds is not None and bonds.words:
            out.append(bonds.line)
        return tuple(out)

    def at(self, temperature_k: float) -> "Probe":
        """THE PROBE RE-WEIGHTED for the thermal state at ``temperature_k``
        (`engines/vibration-record.md` § 4 and § 9, item 6): the weights the
        toolkit's one rule gives frames placed elsewhere
        (:func:`weights_of_frames`) at the same nodes, and what it says of
        them, in the nodes' words -- the share of that state's motion beyond
        the outer nodes; for three, that they are blind to its shape."""
        state = probe_state(temperature_k)
        found = weights_of_frames(
            _probe_distribution(self._frequency, state), self._q, noun="node")
        return replace(self, weights=np.asarray(found.weights, dtype=float),
                       temperature_k=float(state["temperature_k"]),
                       reweighted=tuple(found.said))

    def to_wire(self) -> Dict[str, Any]:
        """The probe as the load door serves it (`web/spectra.md` § 3.1):
        the record's values and every view but the bonds' numbers, each a
        JSON value -- the load serves no bond's numbers (the user,
        2026-12-02); the bond check's line is in its ``said``."""
        return {
            "temperature_k": self.temperature_k,
            "state": dict(self.state),
            "q_amu12_ang": self.q_amu12_ang,
            "weights": [float(w) for w in self.weights],
            "mo_energies_eh": self.mo_energies_eh,
            "scf_energies_eh": self.scf_energies_eh,
            "orbital_match": self.orbital_match,
            "homo_index_in_window": self.homo_index_in_window,
            "marks": self.marks,
            "average_eh": self.average_eh, "shift_eh": self.shift_eh,
            "slope_eh_per_amu12_ang": self.slope_eh_per_amu12_ang,
            "coupling_eh": self.coupling_eh, "huang_rhys": self.huang_rhys,
            "even_share": self.even_share, "noise_ratio": self.noise_ratio,
            "harmonicity": self.harmonicity,
            "largest_move_ang": self.largest_move_ang,
            "gap_eh": self.gap_eh, "gap_shift_eh": self.gap_shift_eh,
            "scf_conv_tol": self.scf_conv_tol,
            "scf_conv_tol_grad": self.scf_conv_tol_grad,
            "said": list(self.said)}


# --------------------------------------------------------------------- #
#  One mode, as a person computes with it                               #
#  (`engines/vibration-record.md` § 6)                                  #
# --------------------------------------------------------------------- #

def _positions(numbers: Sequence[int]) -> Tuple[int, ...]:
    """EACH MODE'S PLACE IN ITS VIBRATION'S ``modes``, from its number:
    mode ``k`` at ``k - 1``, as every vibration orders its modes
    (`engines/vibration-record.md` § 6) -- the one conversion every door
    asks."""
    return tuple(int(k) - 1 for k in numbers)


@dataclass(frozen=True)
class DegenerateSet:
    """A SET OF MODES OF ONE FREQUENCY (`engines/vibration.md` § 4.5): its
    modes' numbers, ascending; their mean frequency and their spread,
    highest less lowest, cm-1 -- as the modes were diagonalised, so a turn
    leaves the spread the calculation gave the set."""
    modes: Tuple[int, ...]
    frequency_cm1: float
    spread_cm1: float

    @property
    def positions(self) -> Tuple[int, ...]:
        """Its modes' places in its vibration's ``modes``, from 0
        (:func:`_positions`)."""
        return _positions(self.modes)

    @classmethod
    def of_rows(cls, rows: Sequence[Mapping[str, Any]]
                ) -> Tuple["DegenerateSet", ...]:
        """THE SETS A RESULT STATES (`degenerate_sets`, § 6.2;
        `normal_modes.degenerate_set_rows`), each row a set -- the one
        reading of the table every door asks."""
        return tuple(cls(tuple(int(k) for k in x["modes"]),
                         float(x["frequency_cm1"]), float(x["spread_cm1"]))
                     for x in rows or ())


def degenerate_set_totals(values: Mapping[int, Optional[float]],
                          sets: Sequence["DegenerateSet"]
                          ) -> Tuple[Tuple[Tuple[int, ...], float], ...]:
    """EACH DEGENERATE SET'S TOTAL of a per-mode strength (`engines/
    vibration.md` § 4.5, `engines/vibration-record.md` § 6): ``values`` a
    mapping ``{mode number: a number}``, ``sets`` a vibration's degenerate sets
    (`Vibration.degenerate_sets`); ``((modes, total), ...)``, each set's
    members summed -- the number every turn of the set shares, where each
    member's is the turn's; a set with a member the values do not state left
    out.  Refused by name: values not a mapping, sets not a vibration's, a
    value that is no number."""
    if not isinstance(values, Mapping):
        raise ValueError(f"values are a mapping {{mode number: a number}} -- "
                         f"a view's {{r.index_1based: r.intensity_km_mol for r "
                         f"in view.modes}}, say; not {type(values).__name__}")
    if isinstance(sets, (str, bytes)) or not all(
            isinstance(g, DegenerateSet) for g in sets):
        raise ValueError("sets are a vibration's degenerate sets "
                         "(v.degenerate_sets), each a DegenerateSet")
    out = []
    for group in sets:
        got = [values.get(int(k)) for k in group.modes]
        if all(v is not None for v in got):
            numbers = [finite_number(v) for v in got]
            if any(x is None for x in numbers):
                raise ValueError(f"the values of {modes_words(group.modes)} "
                                 f"are numbers; got {given_words(got)}")
            out.append((group.modes, float(sum(numbers))))
    return tuple(out)


@dataclass(frozen=True)
class AlignedMode:
    """ONE MODE OF A VIBRATION ALIGNED TO ANOTHER
    (`engines/vibration-record.md` § 6, ``aligned_to``): its number, the
    reference's; the modes of the vibration it was made from, by their numbers;
    its overlap with the reference's mode, and with the span of that mode's
    degenerate set (the same where it is in none), each mode a unit vector in
    its own masses' metric.  The coefficients it is made with, on the modes as
    diagonalised, are the aligned vibration's ``mode_coefficients``."""
    index_1based: int
    from_modes: Tuple[int, ...]
    overlap: float
    overlap_with_set: float


@dataclass(frozen=True, eq=False)
class _Combination:
    """A VIBRATION'S MODES AS COMBINATIONS (`engines/vibration-record.md` § 6):
    ``modes`` the modes as diagonalised, numbered 1 up; ``coefficients`` a row
    per mode of the vibration, in its order, on them -- what
    :attr:`Vibration.mode_coefficients` states."""
    modes: Tuple["Mode", ...]
    coefficients: np.ndarray


@dataclass(frozen=True)
class Mode:
    """One normal mode of a vibration -- every number of
    `engines/vibration-record.md` § 6 derived by this module from what the
    result states, each field the record's, by the data file's name, its unit
    in it: a value the record stores is worked out here by the function the
    record was written with, and the reader has checked the two agree (§ 6.6).
    ``index_1based`` its number, as the result counts it -- of a vibration
    turned or aligned, as that vibration numbers it
    (:attr:`Vibration.mode_coefficients`); ``eigenvector_canonical_per_amu12``
    the record's canonical eigenvector, a row per free atom (§ 6.3);
    ``vibration`` the result it belongs to (left out of its repr and
    comparison), which holds what every mode shares -- the free atoms, the
    masses, the elements, the geometry, the record's temperature, the labels
    and regions, the modes' temperatures -- each reached here by its name;
    ``result_frequency_cm1`` the mode's unscaled harmonic frequency
    -- the result's own, at the vibration's masses where
    :meth:`Vibration.with_masses` changed a free atom's, or its
    combination's where a turn or an alignment made it of several -- where
    the mode's is scaled or replaced (``None`` otherwise).  The pattern over
    every atom is :attr:`eigenvector_canonical_over_atoms_per_amu12`;
    ``probe_record`` the PySCF probe's block its result states
    (`engines/vibration-record.md` § 4), ``None`` for a mode the run did not
    probe -- :attr:`probe` its view."""
    index_1based: int
    frequency_cm1: float
    has_imag: bool
    eigenvector_canonical_per_amu12: np.ndarray = field(repr=False,
                                                        compare=False)
    vibration: Optional["Vibration"] = field(default=None, repr=False,
                                             compare=False)
    result_frequency_cm1: Optional[float] = field(default=None, repr=False)
    probe_record: Optional[Mapping[str, Any]] = field(default=None,
                                                      repr=False,
                                                      compare=False)

    # ---- what every mode shares, its vibration's -------------------------
    @property
    def _v(self) -> "Vibration":
        if self.vibration is None:
            raise ValueError(f"mode {self.index_1based} belongs to no "
                             f"vibration: a mode is built through a "
                             f"Vibration, which holds its atoms")
        return self.vibration

    @property
    def free_atom_idxs(self) -> Tuple[int, ...]:
        return self._v.free_atom_idxs

    @property
    def masses_amu(self) -> np.ndarray:
        return self._v.masses_amu

    @property
    def element_symbols(self) -> Tuple[str, ...]:
        return self._v.element_symbols

    @property
    def positions_ang(self) -> np.ndarray:
        return self._v.positions_ang

    @property
    def record_temperature_k(self) -> Optional[float]:
        return self._v.record_temperature_k

    @property
    def species_labels(self) -> Tuple[str, ...]:
        return self._v.species_labels

    @property
    def regions(self) -> Mapping[str, Tuple[int, ...]]:
        return self._v.regions

    @property
    def mode_temperatures_k(self) -> Tuple[float, ...]:
        return self._v.mode_temperatures_k

    # ---- the mode's own numbers ------------------------------------------
    @property
    def eigenvector_canonical_over_atoms_per_amu12(self) -> np.ndarray:
        """The canonical eigenvector over EVERY atom in the user's order, a
        held atom's row zero -- what each atom's move is ``Q`` times
        (:func:`mode_over_atoms`)."""
        return mode_over_atoms(self.eigenvector_canonical_per_amu12,
                               self.free_atom_idxs, len(self.masses_amu))

    @property
    def zero_point_amplitude_amu12_ang(self) -> Optional[float]:
        """``Q_zp`` at the mode's frequency; ``None`` for an imaginary mode."""
        return zero_point_amplitude_amu12_ang(self.frequency_cm1, self.has_imag)

    @property
    def zero_point_displacement_ang(self) -> Optional[np.ndarray]:
        """Each FREE atom's move at ``Q_zp``, Å, a row per atom of
        :attr:`free_atom_idxs` -- the record's own field and shape (§ 6.3,
        :func:`zero_point_displacement_ang`); ``None`` for an imaginary
        mode.  Every atom's is ``displacement(zero_point_amplitudes=1)``."""
        return zero_point_displacement_ang(
            self.frequency_cm1, self.has_imag,
            self.eigenvector_canonical_per_amu12)

    @property
    def largest_zero_point_move_ang(self) -> Optional[float]:
        """The atom that moves most at ``Q_zp``, its move's length in Å --
        the record's `largest_zero_point_move_ang`
        (:func:`largest_zero_point_move_ang`)."""
        return largest_zero_point_move_ang(
            self.frequency_cm1, self.has_imag,
            self.eigenvector_canonical_per_amu12)

    @property
    def motion_share(self) -> np.ndarray:
        """Each FREE atom's share of the mode's motion, in the order of
        :attr:`free_atom_idxs` -- the record's `motion_share`
        (`engines/vibration-record.md` § 3)."""
        return motion_shares_of(self.eigenvector_canonical_per_amu12,
                                self.masses_amu[list(self.free_atom_idxs)])

    def motion_shares(self, by: str = "element") -> Dict[str, float]:
        """The free atoms' shares summed by group
        (`engines/vibration-record.md` § 6, :func:`shares_by`), largest first,
        each group holding a free atom: ``by="element"`` -- each atom's
        element, its species label's name; ``"label"`` -- its species label as
        written; ``"region"`` -- each of the structure's region labels as
        written (they may overlap, so the sums may add to more than 1; ``{}``
        where the structure has none).  A held atom adds nothing; a mode with
        no motion gives ``{}``."""
        free = list(self.free_atom_idxs)
        shares = self.motion_share
        if by == "element":
            return shares_by([self.element_symbols[i] for i in free], shares)
        if by == "label":
            return shares_by([self.species_labels[i] for i in free], shares)
        if by == "region":
            return shares_by([tuple(label for label, atoms
                                    in self.regions.items() if i in atoms)
                              for i in free], shares)
        raise ValueError(f"motion shares are summed by element, label or "
                         f"region; got {by!r}")

    @property
    def reduced_mass_amu(self) -> Optional[float]:
        """The reduced mass by Gaussian's convention (:func:`reduced_mass_amu`);
        ``None`` for a mode with no motion."""
        return reduced_mass_amu(self.eigenvector_canonical_per_amu12)

    @property
    def force_constant_mdyn_per_ang(self) -> Optional[float]:
        """The force constant by Gaussian's convention
        (:func:`force_constant_mdyn_per_ang`); ``None`` for a mode with no
        motion."""
        return force_constant_mdyn_per_ang(self.frequency_cm1,
                                           self.reduced_mass_amu)

    @property
    def thermal(self) -> Dict[str, Any]:
        """The mode's spread and mean quanta at the modes' own temperatures
        (`engines/vibration-record.md` § 3), ``{temperature_k,
        thermal_spread_amu12_ang, mean_quanta}`` -- each a list over
        :attr:`mode_temperatures_k`, ``None`` for an imaginary mode, which
        holds no thermal state."""
        temps = [float(t) for t in self.mode_temperatures_k]
        spreads, quanta = thermal_row(self.frequency_cm1, self.has_imag,
                                      temps)
        return dict(zip(THERMAL_ROW_KEYS, (temps, spreads, quanta)))

    def displacement(self, q: Optional[float] = None, *,
                     zero_point_amplitudes: Optional[float] = None) -> np.ndarray:
        """Each atom's move (Å, x y z), ``u_A = Q L_A``, at the coordinate
        ``q`` (amu½·Å) or at ``zero_point_amplitudes`` times ``Q_zp``, the
        mode's zero-point amplitude -- one of the two (§ 2b.2)."""
        return atom_moves(self.eigenvector_canonical_over_atoms_per_amu12,
                          self._coordinate(q, zero_point_amplitudes))

    def displaced(self, q: Optional[float] = None, *,
                  zero_point_amplitudes: Optional[float] = None) -> np.ndarray:
        """The geometry at the coordinate: every atom at ``R + Q L``."""
        return displaced(self.positions_ang,
                         self.eigenvector_canonical_over_atoms_per_amu12,
                         self._coordinate(q, zero_point_amplitudes))

    def coordinate(self, moves_ang) -> float:
        """The coordinate a set of atom moves gives along this mode,
        ``Q = sum_A m_A L_A . u_A`` (§ 2b.2)."""
        return coordinate_of(self.eigenvector_canonical_over_atoms_per_amu12,
                             self.masses_amu, moves_ang)

    @property
    def bond_change_per_q_per_amu12(self) -> np.ndarray:
        """Each bond's change per unit ``Q`` in this mode, ``b = (L_a -
        L_b) . e_ab``, Å per amu½·Å, in the order of the vibration's
        ``bonds`` (`engines/vibration.md` § 5.10 ①; :func:`bond_rates`) --
        refused by name for a vibration that states no bonds."""
        v = self._v
        return bond_rates(v.positions_ang, v._checked_bonds(),
                          self.eigenvector_canonical_over_atoms_per_amu12,
                          v.bond_images_ang)[0]

    def bond_stretches(self, q_amu12_ang) -> "BondStretches":
        """What the straight line does to each bond at the coordinate
        ``q_amu12_ang`` -- one number, or a list of them, a frame each
        (`engines/vibration-frames.md` § 4.1): each bond's change, its
        first-order part and its straight-line stretch, against its
        zero-point width -- refused by name for a vibration that states no
        bonds, and for a coordinate that is no finite number
        (`distribution._checked_points`)."""
        q = _checked_points(q_amu12_ang, "frame").reshape(-1, 1)
        k = int(self.index_1based)
        return self._v._bond_stretches([k], q, whose=f"mode {k}",
                                       noun="frame")

    @property
    def probe(self) -> Optional[Probe]:
        """The mode's probe (:class:`Probe`, `engines/vibration-record.md` § 4)
        -- the record's
        values and the views across its nodes; ``None`` for a mode the run
        did not probe."""
        return (None if self.probe_record is None
                else Probe.of(self, self.probe_record))

    @property
    def oscillator(self) -> Oscillator:
        """The mode's oscillator, ``Oscillator(frequency_cm1)`` -- the one a
        chain is placed on (`engines/vibration-frames.md` § 2).  A mode of
        no positive frequency -- an imaginary one, or one at 0 cm-1, which
        is not imaginary (`engines/vibration-record.md` § 2) -- has none,
        refused by name (:meth:`_no_positive_frequency_words`)."""
        if self.zero_point_amplitude_amu12_ang is None:
            raise ValueError(
                self._no_positive_frequency_words("no harmonic state"))
        return Oscillator(self.frequency_cm1)

    def _no_positive_frequency_words(self, what: str) -> str:
        """WHY THE MODE HAS ``what`` -- no harmonic state, no zero-point
        amplitude -- in the one wording its refusals say it in: the mode
        at its frequency, which is not positive -- an imaginary mode's or a
        mode's at 0 cm-1 (`engines/vibration-record.md` § 2: a zero frequency
        is not imaginary)."""
        return (f"mode {self.index_1based}, at {self.frequency_cm1:g} "
                f"{_WAVENUMBER_UNIT}, has no positive frequency (imaginary, "
                f"or zero): it has {what}")

    def bind(self, chain_or_distribution: Any) -> ModeDistribution:
        """THE MODE IN A STATE (`engines/vibration-frames.md` § 2): a chain
        of steps placed on the mode's oscillator, or a distribution of ``x =
        Q / Q_zp`` of the person's own, put in the mode's unit -- an open
        start taking the vibration record's temperature, said
        (:data:`THE_RECORDS`; a record stating none asks for one).  Refused
        by name: an imaginary mode, anything but a chain or a distribution,
        and what placing a chain refuses."""
        return self._bound(chain_or_distribution, self.record_temperature_k,
                           THE_RECORDS)

    def _bound(self, chain_or_distribution: Any,
               temperature_k: Optional[float],
               source: Optional[str]) -> ModeDistribution:
        """The mode bound to a chain or a distribution, an open start taking
        ``temperature_k`` from ``source`` (:func:`_placed`) -- the one rule
        :meth:`bind`, the motion and a set read back ask."""
        chain, state, given, d, t, where = _placed(
            self.oscillator, self.zero_point_amplitude_amu12_ang,
            chain_or_distribution, temperature_k, source)
        return ModeDistribution(self, d, state, chain, given, t, where)

    def with_frequency(self, frequency_cm1: float) -> "Mode":
        """The mode at another frequency -- a scaled or a measured one -- its
        pattern kept (§ 2b.1): ``Q_zp``, its displacement and every spread
        follow from the new frequency; its unscaled frequency -- the
        result's own, or at the vibration's masses -- kept as
        :attr:`result_frequency_cm1`."""
        nu = _checked_frequency(frequency_cm1, "a mode at another frequency")
        return replace(self, frequency_cm1=nu, has_imag=False,
                       result_frequency_cm1=self._result_frequency)

    @property
    def degenerate_partners(self) -> Tuple[int, ...]:
        """The other modes of its degenerate set, by their numbers
        (`engines/vibration.md` § 4.5); ``()`` for a mode of no set."""
        for group in self._v.degenerate_sets:
            if self.index_1based in group.modes:
                return tuple(k for k in group.modes
                             if k != self.index_1based)
        return ()

    @property
    def _result_frequency(self) -> float:
        return (self.frequency_cm1 if self.result_frequency_cm1 is None
                else self.result_frequency_cm1)

    def _coordinate(self, q: Optional[float],
                    zero_point_amplitudes: Optional[float]) -> float:
        """The coordinate ``q``, or ``zero_point_amplitudes`` times ``Q_zp``
        -- one of the two, a number (`units.finite_number`), refused by
        name otherwise: neither or both, a value that is no number, a count
        of zero-point amplitudes of a mode that has none."""
        if (q is None) == (zero_point_amplitudes is None):
            raise ValueError(f"give the coordinate q ({_Q_UNIT}) or "
                             f"zero_point_amplitudes, one of the two")
        if q is not None:
            value = finite_number(q)
            if value is None:
                raise ValueError(f"the coordinate q is a number, in "
                                 f"{_Q_UNIT}; got {given_words(q)}")
            return value
        count = finite_number(zero_point_amplitudes)
        if count is None:
            raise ValueError(f"zero_point_amplitudes is a number, a count of "
                             f"the mode's zero-point amplitude; got "
                             f"{given_words(zero_point_amplitudes)}")
        q_zp = self.zero_point_amplitude_amu12_ang
        if q_zp is None:
            raise ValueError(
                self._no_positive_frequency_words("no zero-point amplitude"))
        return count * q_zp


@dataclass(frozen=True, eq=False)
class Vibration:
    """A vibration result's modes, as a person computes with them
    (`engines/vibration-record.md` § 6): ``modes`` in the result's order
    (``modes[6]`` is mode 7; :meth:`mode` by number), each bound to this
    vibration; what every mode shares -- ``free_atom_idxs``, every atom's
    ``masses_amu`` and ``element_symbols`` (its species label's name),
    ``positions_ang`` the geometry the modes were taken at, the record's
    temperature (its thermochemistry's, which a state asked without one takes),
    ``species_labels`` and ``regions`` as written, the modes' temperatures the
    record states its spreads at; ``frequency_scale`` the factor every mode's
    frequency was scaled by (1 for the unscaled frequency -- the result's own,
    or at the vibration's masses); and where it came from -- ``read_path`` the
    path read, as given (the result file, or the run's folder); ``structure``
    the structure the result states (its reader fills it); ``result_sha256``
    the result JSON's (the read door's); ``run`` the run's folder and
    ``relaxation_calculation`` frame 0's record of the relaxation its geometry
    came from -- filled where a run's folder is read
    (`vibration_frames.vibration_of_run`), ``None`` else -- and
    ``relaxation_said``, why there is none, in words.  ``bonds`` the bonds a
    mode can move (`engines/vibration.md` § 5.10 ①): the structure's bonds by
    the vibration's bond rule, as its reader finds them on the host
    (`chemistry.bonds_of`), kept here where a free atom is at one end or both
    -- a bond between two held atoms never moves -- each ``(a, b)``, ``a < b``,
    in order; ``None`` for a vibration built by hand without them, whose bond
    calls are refused by name.  ``bonds`` may be given as `chemistry.Bond`
    records -- ``(a, b, image_ang)`` -- or as pairs beside ``bond_images_ang``:
    each bond's translation of ``b``'s image it reaches across the cell's
    boundary, zero inside it, kept here aligned with ``bonds``.
    ``hessian_eh_per_bohr2`` the force constants the result stores, ``(n_free,
    3, n_free, 3)`` in Eh/bohr^2 (``None`` for a vibration built by hand
    without them), ``engine_axis_kinds`` the axes its engine computed on and
    ``engine_cell_ang`` the box, where one of them repeats -- what
    :meth:`with_masses` diagonalises with, the reader's one answer
    (`spectra.results.computed_on`); ``result_masses_amu`` the masses the
    result states, its modes' as read
    -- ``masses_amu`` as given where not given -- which :meth:`with_masses`
    keeps; :attr:`masses_given_amu` each atom whose mass is not the
    result's, said in words by :attr:`mass_source`; ``said`` what reading
    the path said -- which run a folder that is no run's folder was read
    as (`vibration_frames`, the motion toolkit's read door, fills it) --
    ``()`` where it said nothing, and for a vibration built by hand; a view
    at other masses or another scale keeps it, as it keeps ``read_path``:
    the same path read."""
    modes: Tuple[Mode, ...]
    free_atom_idxs: Tuple[int, ...] = field(repr=False)
    masses_amu: np.ndarray = field(repr=False)
    element_symbols: Tuple[str, ...] = field(repr=False)
    positions_ang: np.ndarray = field(repr=False)
    record_temperature_k: Optional[float] = None
    species_labels: Tuple[str, ...] = field(default=(), repr=False)
    regions: Mapping[str, Tuple[int, ...]] = field(default_factory=dict,
                                                   repr=False)
    mode_temperatures_k: Tuple[float, ...] = field(default=(), repr=False)
    frequency_scale: float = 1.0
    read_path: str = ""
    run: Optional[Any] = field(default=None, repr=False)
    result_sha256: Optional[str] = field(default=None, repr=False)
    structure: Optional[Any] = field(default=None, repr=False)
    relaxation_calculation: Optional[Mapping[str, Any]] = field(
        default=None, repr=False)
    relaxation_said: str = field(default="", repr=False)
    bonds: Optional[Tuple[Tuple[int, int], ...]] = field(default=None,
                                                         repr=False)
    bond_images_ang: Optional[Tuple[Tuple[float, float, float], ...]] = field(
        default=None, repr=False)
    hessian_eh_per_bohr2: Optional[np.ndarray] = field(default=None,
                                                       repr=False)
    engine_axis_kinds: Optional[Tuple[str, str, str]] = field(default=None,
                                                              repr=False)
    engine_cell_ang: Optional[np.ndarray] = field(default=None, repr=False)
    result_masses_amu: Optional[np.ndarray] = field(default=None, repr=False)
    said: Tuple[str, ...] = field(default=(), repr=False)
    #: THE MODES OF ONE FREQUENCY AS DIAGONALISED (`engines/vibration.md`
    #: § 4.5) -- the result's, or at other masses the rule's on the new
    #: modes -- numbered as the modes as diagonalised, each set's frequency
    #: and spread unscaled; :attr:`degenerate_sets` states them numbered as
    #: this vibration's modes, at its scale.
    diagonalised_sets: Tuple[DegenerateSet, ...] = field(default=(),
                                                        repr=False)
    #: THE MODES AS DIAGONALISED AND EACH MODE'S COEFFICIENTS ON THEM,
    #: where this vibration's are combinations of them
    #: (:meth:`with_set_turned`, :meth:`aligned_to`, a frame set read back);
    #: ``None`` where its modes are they -- :attr:`mode_coefficients`
    #: states it.
    combination: Optional[_Combination] = field(default=None, repr=False)
    #: WHERE EACH MODE CAME FROM, where :meth:`aligned_to` made it.
    alignment: Optional[Tuple[AlignedMode, ...]] = field(default=None,
                                                         repr=False)

    def __post_init__(self):
        object.__setattr__(self, "masses_amu",
                           np.asarray(self.masses_amu, dtype=float))
        object.__setattr__(self, "result_masses_amu", np.array(
            self.masses_amu if self.result_masses_amu is None
            else self.result_masses_amu, dtype=float))
        object.__setattr__(self, "positions_ang",
                           np.asarray(self.positions_ang, dtype=float))
        object.__setattr__(self, "modes", tuple(
            replace(m, vibration=self) for m in self.modes))
        if self.combination is not None:
            object.__setattr__(self, "combination", replace(
                self.combination, modes=tuple(
                    replace(m, vibration=self)
                    for m in self.combination.modes)))
        if self.bonds is not None:
            pairs, images = self._moving(self.bonds, self.bond_images_ang)
            object.__setattr__(self, "bonds", pairs)
            object.__setattr__(self, "bond_images_ang", images)

    def _moving(self, bonds, images
                ) -> Tuple[Tuple[Tuple[int, int], ...],
                           Tuple[Tuple[float, float, float], ...]]:
        """The bonds a mode can move -- a free atom at one end or both --
        each ``(a, b)``, ``a < b``, in order, once, and each one's image
        translation beside it (a bond's own, ``(a, b, image_ang)``, else
        ``images``' entry, else none: inside the cell), turned with the bond
        where ``a > b`` was given; a bond that is not two atoms of this
        vibration refused by name."""
        n = len(self.masses_amu)
        free = set(int(i) for i in self.free_atom_idxs)
        given = list(bonds)
        if images is not None and len(list(images)) != len(given):
            raise ValueError(f"{len(list(images))} bond images for "
                             f"{len(given)} bonds: one per bond")
        kept: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
        for k, bond in enumerate(given):
            entry = tuple(bond)
            atoms = tuple(int(i) for i in entry[:2])
            if len(entry) not in (2, 3) or atoms[0] == atoms[1] or not all(
                    0 <= i < n for i in atoms):
                raise ValueError(f"a bond is two atoms of the vibration's "
                                 f"{n}, by index from 0, and the image it "
                                 f"reaches; got {given_words(bond)}")
            image = (entry[2] if len(entry) == 3
                     else (list(images)[k] if images is not None
                           else (0.0, 0.0, 0.0)))
            t = tuple(float(x) for x in image)
            if atoms[0] > atoms[1]:
                atoms, t = (atoms[1], atoms[0]), tuple(-x for x in t)
            if free & set(atoms) and atoms not in kept:
                kept[atoms] = t
        pairs = tuple(sorted(kept))
        return pairs, tuple(kept[p] for p in pairs)

    def _checked_bonds(self) -> Tuple[Tuple[int, int], ...]:
        """The bonds a mode can move, or refused by name where the
        vibration states none."""
        if self.bonds is None:
            raise ValueError(
                "this vibration states no bonds -- the result's reader finds "
                "them by the vibration's bond rule (chemistry.bonds_of); a "
                "Vibration built by hand is given them as bonds=...")
        return self.bonds

    @cached_property
    def bond_zero_point_widths_ang(self) -> np.ndarray:
        """EACH BOND'S OWN ZERO-POINT WIDTH, Å, in the order of ``bonds``
        (`engines/vibration.md` § 5.10 ①; science § 2b.6): ``sqrt(sum_k
        s_k^2 Q_zp,k^2)`` over every real mode -- the r.m.s. of the bond's
        length in the ground state, to first order, whatever the
        temperature; the yardstick a straight-line stretch is read against.
        Refused by name for a vibration that states no bonds."""
        pairs = self._checked_bonds()
        real = [m for m in self.modes
                if m.zero_point_amplitude_amu12_ang is not None]
        if not pairs or not real:
            return np.zeros(len(pairs))
        rates = bond_rates(self.positions_ang, pairs,
                           self._rows([m.index_1based for m in real]),
                           self.bond_images_ang)
        q_zp = np.array([m.zero_point_amplitude_amu12_ang for m in real])
        return np.sqrt(np.sum((rates * q_zp[:, None]) ** 2, axis=0))

    def _bond_stretches(self, numbers: Sequence[int], q_amu12_ang, *,
                        whose: str, noun: str,
                        snapshots: bool = False) -> "BondStretches":
        """THE BOND CHECK every holder of frames asks
        (`engines/vibration-frames.md` § 4.1): at each row of coordinates
        ``q_amu12_ang`` (frames x modes) along the modes numbered
        ``numbers``, each bond's change, its first-order part and the
        straight-line stretch (:func:`bond_stretches_of`), beside its length
        and its zero-point width -- ``whose`` and ``noun`` what its words
        call the motion and a frame, ``snapshots`` a snapshot set's, its
        frame 0 the reference (:class:`BondStretches`)."""
        pairs = self._checked_bonds()
        change, first, stretch = bond_stretches_of(
            self.positions_ang, pairs, self._rows(numbers), q_amu12_ang,
            self.bond_images_ang)
        return BondStretches(
            atoms=pairs,
            elements=tuple((self.element_symbols[a], self.element_symbols[b])
                           for a, b in pairs),
            length_ang=self._bond_lengths(),
            zero_point_width_ang=self.bond_zero_point_widths_ang,
            change_ang=change, first_order_ang=first,
            straight_line_stretch_ang=stretch,
            image_ang=np.asarray(self.bond_images_ang,
                                 dtype=float).reshape(-1, 3),
            whose=whose, noun=noun, snapshots=snapshots)

    def _bond_lengths(self) -> np.ndarray:
        """Each bond's length, ``|R_a - R_b - t_ab|``, Å."""
        return np.linalg.norm(_separations(self.positions_ang,
                                           _pairs(self._checked_bonds()),
                                           self.bond_images_ang), axis=1)

    def mode(self, number: int) -> Mode:
        """The mode numbered ``number``, as the result counts it -- or, of a
        vibration aligned to another, as that one does (``index_1based``)
        -- THE ONE RULE of a mode's number, every door
        asking it: a whole number, 1 or more, an integer as every count is
        (`units.whole_number`: Python's or numpy's, never a float -- ``3.0``
        is no mode number -- never true/false), refused by name, as a number
        the result holds none of is."""
        number = whole_number(number, "a mode's number", 1)
        for m in self.modes:
            if m.index_1based == number:
                return m
        raise ValueError(f"the result has no mode {number!r}: its modes are "
                         f"numbered {self.modes[0].index_1based} to "
                         f"{self.modes[-1].index_1based}" if self.modes else
                         "the result has no modes")

    def _rows(self, numbers: Sequence[int]) -> np.ndarray:
        """The modes numbered ``numbers`` over every atom (modes x atoms x
        3)."""
        if not len(numbers):
            return np.zeros((0, len(self.masses_amu), 3))
        return np.stack([self.mode(int(k)).eigenvector_canonical_over_atoms_per_amu12
                         for k in numbers])

    def _moves(self, numbers: Sequence[int], q_amu12_ang) -> np.ndarray:
        """Every atom's move for each row of coordinates ``q_amu12_ang``
        (frames x modes) along the modes numbered ``numbers``,
        ``sum_k Q_k L_k`` (frames x atoms x 3) -- the one rule every
        geometry of several modes is built by (§ 3.2)."""
        q = np.atleast_2d(np.asarray(q_amu12_ang, dtype=float))
        return np.einsum("fk,kai->fai", q, self._rows(numbers))

    def displaced(self, coordinates: Mapping[int, float]) -> np.ndarray:
        """The geometry for coordinates a person gives
        (`engines/vibration-frames.md` § 3.2): every atom at
        ``R^0 + sum_k Q_k L_k``, the modes by number, ``Q`` in amu½·Å --
        the relaxed geometry itself for none.  Refused by name: a mode the
        result holds none of (:meth:`mode`), a coordinate that is no number
        (`units.finite_number`)."""
        given = dict(coordinates)
        numbers = [self.mode(k).index_1based for k in given]
        if not numbers:
            return np.array(self.positions_ang, dtype=float, copy=True)
        q = []
        for k, value in zip(numbers, given.values()):
            v = finite_number(value)
            if v is None:
                raise ValueError(f"mode {k}'s coordinate is a number, in "
                                 f"{_Q_UNIT}; got {given_words(value)}")
            q.append(v)
        return self.positions_ang + self._moves(numbers, [q])[0]

    @property
    def _content(self) -> Tuple[Any, ...]:
        """What makes two vibrations one: each mode's number, frequency,
        whether imaginary and pattern; the masses, the geometry, the free
        atoms and the frequency scale -- however many times it was read."""
        return (tuple(self.free_atom_idxs), self.masses_amu.tobytes(),
                self.positions_ang.tobytes(), float(self.frequency_scale),
                tuple((m.index_1based, float(m.frequency_cm1), m.has_imag,
                       np.asarray(m.eigenvector_canonical_per_amu12,
                                  dtype=float).tobytes())
                      for m in self.modes))

    @property
    def degenerate_sets(self) -> Tuple[DegenerateSet, ...]:
        """THE MODES OF ONE FREQUENCY (`engines/vibration.md` § 4.5): each
        set its modes' numbers and, as the modes were diagonalised -- the
        result's, or at other masses the rule's -- their mean frequency and
        spread, at this vibration's scale; a turn or an alignment keeps
        them.  ``()`` where the structure has none."""
        f = float(self.frequency_scale)
        out = []
        for x in self.diagonalised_sets:
            out.append(DegenerateSet(self._numbered(x.modes),
                                     x.frequency_cm1 * f, x.spread_cm1 * f))
        return tuple(sorted(out, key=lambda g: g.modes))

    def _numbered(self, diagonalised: Sequence[int]) -> Tuple[int, ...]:
        """THE NUMBERS OF THIS VIBRATION'S MODES MADE OF the modes as
        diagonalised numbered ``diagonalised`` -- each mode whose
        coefficients lie on them (:attr:`mode_coefficients`): the set as
        this vibration numbers it, a turn or an alignment's renumbering
        read from the one statement."""
        if self.combination is None:
            return tuple(int(k) for k in diagonalised)
        columns = list(_positions(diagonalised))
        rows = np.abs(self.combination.coefficients)[:, columns].sum(axis=1)
        return tuple(sorted(m.index_1based for m, w in zip(self.modes, rows)
                            if w > 0.0))

    @property
    def mode_coefficients(self) -> np.ndarray:
        """EACH MODE'S COEFFICIENTS ON THE MODES AS DIAGONALISED
        (`engines/vibration-record.md` § 6): a row per mode, in the order of
        ``modes``, a column per mode as diagonalised, in its number's order --
        the identity where no set was turned and nothing aligned.  At the
        result's own masses, a mode's dipole or polarizability change is its
        row times the result's per-mode changes."""
        if self.combination is not None:
            return np.array(self.combination.coefficients, dtype=float,
                            copy=True)
        return np.eye(len(self.modes))

    def _rebuilt(self, numbers: Sequence[int], coefficients) -> "Vibration":
        """THE ONE DOOR A COMBINATION IS MADE BY: the vibration whose modes,
        numbered ``numbers`` in order, are each row of ``coefficients`` on
        the modes as diagonalised -- ``sum_c C_jc L_c``, its eigenvalue
        ``sum_c C_jc^2 lambda_c`` from each frequency the modes hold, the
        scaled and the unscaled, exact for modes of a diagonalisation; a row
        that is one of them unturned keeps that mode, its probe with it, a
        row of several or one turned over keeps none.  :meth:`with_set_turned`,
        :meth:`aligned_to` and a frame set read back (`vibration_frames`)
        ask it."""
        base = (self.combination.modes if self.combination is not None
                else self.modes)
        C = np.asarray(coefficients, dtype=float)
        # A COEFFICIENT ROUNDING LEFT AT ZERO OR ONE is that number: a mode
        # aligned onto itself is the mode, not a combination of it.
        C = np.where(np.abs(C) < 1e-12, 0.0, C)
        C = np.where(np.abs(np.abs(C) - 1.0) < 1e-12, np.sign(C), C)
        rows = np.array([m.eigenvector_canonical_per_amu12 for m in base])

        def eigen(freqs, c):
            # THE ONE CONVERSION both ways (`normal_modes.eigenvalues_of`,
            # `frequencies_cm1`): sum_c c^2 lambda_c, back to cm-1.
            return float(frequencies_cm1(
                [float(np.asarray(c) ** 2 @ eigenvalues_of(freqs))])[0])
        modes = []
        for number, c in zip(numbers, C):
            nonzero = np.flatnonzero(c)
            if len(nonzero) == 1 and c[nonzero[0]] == 1.0:
                modes.append(replace(base[nonzero[0]], index_1based=int(number)))
                continue
            nu = eigen([m.frequency_cm1 for m in base], c)
            unscaled = (None if all(m.result_frequency_cm1 is None
                                    for m in base)
                        else eigen([m._result_frequency for m in base], c))
            modes.append(Mode(index_1based=int(number), frequency_cm1=nu,
                              has_imag=is_imaginary(nu),
                              eigenvector_canonical_per_amu12=np.tensordot(
                                  c, rows, axes=1),
                              result_frequency_cm1=unscaled))
        identity = (len(C) == len(base) and np.array_equal(C, np.eye(len(C)))
                    and list(numbers) == [m.index_1based for m in base])
        # AN ALIGNMENT IS OF THE MODES IT MADE: a new combination drops it
        # (`aligned_to` states its own after).
        return replace(self, modes=tuple(modes),
                       combination=(None if identity
                                    else _Combination(tuple(base), C.copy())),
                       alignment=None)

    def with_set_turned(self, modes: Sequence[int],
                        rotation: Any) -> "Vibration":
        """A DEGENERATE SET TURNED (`engines/vibration-record.md` § 6): the
        vibration with ``modes`` -- two or more of one degenerate set, in the
        order ``rotation``'s rows combine them -- replaced by ``L'_j = sum_i
        R_ji L_i``, each under the number of the ``j``-th mode given, its
        eigenvalue ``sum_c C'_jc^2 lambda_c`` on the modes as diagonalised
        (``C'`` its row of :attr:`mode_coefficients`, the rotation's rows of
        the given modes' rows), no probe.  ``rotation`` a ``k x k`` orthogonal
        matrix, or ``k`` coefficients -- the first new mode -- the others the
        given modes in their order, each made orthogonal to the ones before it
        and normalised (one left out where it lies in their span).  Turns
        compound, and :attr:`mode_coefficients` states every mode on the modes
        as diagonalised; an alignment it had is no longer its modes', and
        goes."""
        if isinstance(modes, (str, bytes)) or not isinstance(
                modes, (Sequence, np.ndarray)) or np.ndim(modes) != 1:
            raise ValueError(f"modes are two or more mode numbers of one "
                             f"degenerate set, as a list -- not "
                             f"{given_words(modes)}")
        numbers = [self.mode(k).index_1based for k in modes]
        sets = self.degenerate_sets
        sets_said = ("its sets are " + "; ".join(
            "(" + ", ".join(str(k) for k in g.modes) + ")" for g in sets)
            if sets else "it has none")
        twice = sorted({k for k in numbers if numbers.count(k) > 1})
        if twice:
            raise ValueError(f"{modes_words(twice)} given twice: a turn is "
                             f"of two or more different modes of one "
                             f"degenerate set")
        if len(numbers) < 2:
            raise ValueError(f"a turn is of two or more modes of one "
                             f"degenerate set; got {modes_words(numbers)}")
        if not any(set(numbers) <= set(g.modes) for g in sets):
            raise ValueError(f"{modes_words(numbers)} are not of one "
                             f"degenerate set of this vibration: {sets_said}")
        k = len(numbers)
        given = np.asarray(rotation, dtype=object)
        values = [finite_number(x) for x in given.ravel()]
        if given.shape == (k,):
            if any(x is None for x in values) or not any(values):
                raise ValueError(f"the coefficients of the first new mode "
                                 f"are {k} numbers, not all zero; got "
                                 f"{given_words(rotation)}")
            R = self._completed(np.array(values, dtype=float))
        else:
            R = (None if given.shape != (k, k) or any(x is None
                                                      for x in values)
                 else np.array(values, dtype=float).reshape(k, k))
            if R is None or np.abs(R @ R.T - np.eye(k)).max() > 1e-8:
                raise ValueError(f"a rotation of {k} modes is a {k} x {k} "
                                 f"orthogonal matrix of numbers (within "
                                 f"1e-8), or {k} coefficients of the first "
                                 f"new mode; got {given_words(rotation)}")
        index = list(_positions(numbers))
        C = self.mode_coefficients
        C[index] = R @ C[index]
        return self._rebuilt([m.index_1based for m in self.modes], C)

    @staticmethod
    def _completed(first: np.ndarray) -> np.ndarray:
        """A ROTATION FROM ITS FIRST ROW'S COEFFICIENTS: the coefficients
        normalised, then each of the given modes in their order made
        orthogonal to the rows before it and normalised, one lying in their
        span left out (Gram-Schmidt)."""
        k = len(first)
        rows = [first / np.linalg.norm(first)]
        for e in np.eye(k):
            v = e - sum((e @ r) * r for r in rows)
            if np.linalg.norm(v) > 1e-8 and len(rows) < k:
                rows.append(v / np.linalg.norm(v))
        return np.array(rows)

    def aligned_to(self, reference: "Vibration") -> "Vibration":
        """THIS VIBRATION'S MODES IN ``reference``'S ORDER, each turned onto
        the reference's mode it matches (`engines/vibration-record.md` § 6):
        matched one to one on each mode's weight in the span of the reference
        mode's degenerate set, a mode of no set turned by its overlap's sign, a
        degenerate set of this vibration by the orthogonal turn nearest its
        overlap block (`normal_modes.aligned_modes`) -- each overlap stated
        (:attr:`alignment`), each mode's coefficients on the modes as
        diagonalised (:attr:`mode_coefficients`).  At its own masses and
        frequencies, its sets numbered as the modes they went to; a mode made
        of others, or turned over, has no probe.  Refused by name: a reference
        that is not a vibration, or has other free atoms or another count of
        modes."""
        if not isinstance(reference, Vibration):
            raise ValueError(f"a vibration is aligned to another vibration; "
                             f"got {type(reference).__name__}")
        if tuple(reference.free_atom_idxs) != tuple(self.free_atom_idxs):
            raise ValueError("two vibrations are aligned over the same free "
                             "atoms: the reference holds others")
        if len(reference.modes) != len(self.modes):
            raise ValueError(f"two vibrations are aligned mode for mode: "
                             f"this one has {len(self.modes)}, the "
                             f"reference {len(reference.modes)}")
        rows_out = aligned_modes(
            [m.eigenvector_canonical_per_amu12 for m in self.modes],
            self.masses_amu[list(self.free_atom_idxs)],
            [list(g.positions) for g in self.degenerate_sets],
            [m.eigenvector_canonical_per_amu12 for m in reference.modes],
            reference.masses_amu[list(reference.free_atom_idxs)],
            [list(g.positions) for g in reference.degenerate_sets])
        C_self = self.mode_coefficients
        numbers, C, said = [], [], []
        for j, (_, sources, coefficients, overlap, with_set) in enumerate(
                rows_out):
            numbers.append(reference.modes[j].index_1based)
            C.append(np.asarray(coefficients) @ C_self[list(sources)])
            said.append(AlignedMode(
                index_1based=numbers[-1],
                from_modes=tuple(sorted(self.modes[k].index_1based
                                        for k in sources)),
                overlap=overlap, overlap_with_set=with_set))
        # ITS SETS FOLLOW from the one statement (:attr:`degenerate_sets`).
        return replace(self._rebuilt(numbers, np.array(C)),
                       alignment=tuple(said))

    def with_frequency_scale(self, factor: float) -> "Vibration":
        """Every mode at ``factor`` times its frequency, each pattern kept
        (science § 2b.1) -- applied to the frequencies it holds, so two scales
        compound; the unscaled frequency -- the result's own, at the
        vibration's masses, or a combination's -- kept on each mode
        (:attr:`Mode.result_frequency_cm1`) and the factor from it stated
        (``frequency_scale``)."""
        f = finite_number(factor)
        if f is None or not f > 0.0:
            raise ValueError(f"a frequency scale is a positive number; got "
                             f"{given_words(factor)}")
        return self._at_total(f * self.frequency_scale)

    def _at_total(self, total: float) -> "Vibration":
        """The vibration at ``total`` times the unscaled frequencies -- the
        result's own, at the vibration's masses, or a combination's -- THE
        ONE PLACE a
        vibration is set at a scale (:meth:`with_frequency_scale` and a
        frame set read back at its own scale ask it): at 1 each mode at its
        unscaled frequency; else at ``total`` times it, the unscaled one
        kept."""
        total = float(total)

        def at_total(modes):
            if total == 1.0:
                return tuple(replace(m, frequency_cm1=m._result_frequency,
                                     result_frequency_cm1=None)
                             for m in modes)
            return tuple(replace(m, frequency_cm1=m._result_frequency * total,
                                 result_frequency_cm1=m._result_frequency)
                         for m in modes)
        return replace(self, modes=at_total(self.modes), frequency_scale=total,
                       combination=(
                           None if self.combination is None
                           else replace(self.combination, modes=at_total(
                               self.combination.modes))))

    @property
    def masses_given_amu(self) -> Dict[int, float]:
        """EACH ATOM WHOSE MASS IS NOT THE RESULT'S -- ``{atom index from 0:
        mass in amu}``, in order, ``{}`` at the result's own masses
        (``result_masses_amu``): the atoms :meth:`with_masses` set, an atom
        given its own mass again, the result's exactly, not among them."""
        return {i: float(self.masses_amu[i])
                for i in range(len(self.masses_amu))
                if self.masses_amu[i] != self.result_masses_amu[i]}

    def _free_masses_differ(self, masses_amu) -> bool:
        """THE ONE RULE OF "AT OTHER MASSES" (`engines/vibration-record.md`
        § 6): whether ``masses_amu`` give a free atom a mass other than this
        vibration's -- a held atom's enters no mode.  Asked by
        :meth:`with_masses`, its modes kept where none does, and by a mode's
        frequency's words, the harmonic one at the vibration's masses where the
        result's masses give one (:func:`_frequency_words`)."""
        free = [int(i) for i in self.free_atom_idxs]
        return not np.array_equal(
            np.asarray(masses_amu, dtype=float)[free], self.masses_amu[free])

    @property
    def mass_source(self) -> str:
        """WHICH MASSES THE MODES ARE WEIGHTED BY, in words -- a frame set's
        ``mass_source`` row (`engines/vibration-frames.md` § 5.1): the
        standard atomic weights a molbuilder vibration's deck states
        (`chemistry.MASS_SOURCE`), and each atom whose mass is not the
        result's (:attr:`masses_given_amu`), in the one spelling of an atom
        (`structure.atom_words`), with its mass as given."""
        # ON THE HOST ALONE, as a frame set's writer is: `chemistry` does
        # not travel, and nothing beside a job asks a vibration's masses'
        # words.
        from .chemistry import MASS_SOURCE
        given = self.masses_given_amu
        if not given:
            return MASS_SOURCE
        return MASS_SOURCE + " but " + ", ".join(
            f"{atom_words(i, self.element_symbols)} {m!r} amu"
            for i, m in given.items())

    def with_masses(self, masses: Mapping[int, float]) -> "Vibration":
        """THE MODES AT OTHER MASSES -- an isotope
        (`engines/vibration-record.md` § 6): ``masses`` a mapping from an
        atom's index, from 0 in the user's order, to its mass in amu; every
        atom not named keeps the mass it has, so two calls compound.  Every
        mode is diagonalised again from the force constants the result stores,
        through the one harmonic path on a stored block
        (`normal_modes.modes_of_block`, § 4.5) at the new masses, the
        vibration's frequency scale kept, its degenerate sets read again on the
        new modes by the structure's symmetry (an isotope breaks the symmetry
        it breaks), and a turn or an alignment of this vibration's modes not
        carried: the new modes are the modes as diagonalised
        (``mode_coefficients`` the identity, ``alignment`` none); where no free
        atom's mass changes (:meth:`_free_masses_differ`) -- only held atoms',
        or an atom given the mass it has -- the modes are kept as they are, and
        keep their probe: a held atom's mass enters no mode.  A view: a new
        `Vibration`, its strengths none (a vibration holds none: the result's
        are at its own masses); where a free atom's mass changes, its modes no
        probe -- the probe's nodes are along the run's own modes -- and a
        vibration once at other masses carries none after, even given the
        result's masses back: its modes were diagonalised again.  Refused by
        name: masses that are not such a mapping, an index that is not an atom
        of the vibration, a mass that is not one positive number
        (`units.finite_number`), a result that holds no modes yet
        (:data:`NO_MODES_YET`), and -- where a free atom's mass changes -- a
        vibration built by hand that states no force constants, and one that
        states no axes its engine computed on (``engine_axis_kinds``), no box
        (``engine_cell_ang``) where one of them repeats, or no species label
        per atom (``species_labels``), which the sets are read by."""
        if not isinstance(masses, Mapping):
            raise ValueError(f"masses are a mapping {{atom index from 0: "
                             f"mass in amu}} -- not {given_words(masses)}")
        n = len(self.masses_amu)
        masses_new = np.array(self.masses_amu, dtype=float, copy=True)
        for key, value in masses.items():
            i = whole_number(key, "an atom's index", 0)
            if i >= n:
                raise ValueError(f"an atom's index is at most {n - 1}, the "
                                 f"vibration's last atom in the user's "
                                 f"order; got {given_words(key)}")
            mass = finite_number(value)
            if mass is None or not mass > 0.0:
                raise ValueError(f"a mass is one positive number, in amu -- "
                                 f"not {given_words(value)} for "
                                 f"{atom_words(i, self.element_symbols)}")
            masses_new[i] = mass
        if not self.modes:
            raise ValueError(NO_MODES_YET)
        if not self._free_masses_differ(masses_new):
            return replace(self, masses_amu=masses_new)
        if self.hessian_eh_per_bohr2 is None:
            raise ValueError("this vibration states no force constants "
                             "(hessian_eh_per_bohr2): its modes cannot be "
                             "diagonalised again")
        if self.engine_axis_kinds is None:
            raise ValueError("this vibration states no axes its engine "
                             "computed on (engine_axis_kinds): its modes "
                             "cannot be diagonalised again")
        kinds = tuple(str(k) for k in self.engine_axis_kinds)
        cell = self.engine_cell_ang
        if cell is None and any(k != "isolated" for k in kinds):
            raise ValueError("this vibration states no box (engine_cell_ang): "
                             "an axis it was computed on repeats, and its box "
                             "is needed")
        if len(self.species_labels) != n:
            raise ValueError("this vibration states no species label per "
                             "atom (species_labels): its degenerate sets "
                             "cannot be read again")
        # THE ONE HARMONIC PATH (`spectra.normal_modes.modes_of_block`).
        lam, rows, _ = modes_of_block(
            self.hessian_eh_per_bohr2, self.free_atom_idxs, masses_new,
            self.positions_ang, kinds, cell=cell)
        # UNSCALED, then set at the vibration's scale by `_at_total`, the
        # one place a scale is set.
        modes = tuple(
            Mode(index_1based=k + 1, frequency_cm1=float(nu),
                 has_imag=is_imaginary(float(nu)),
                 eigenvector_canonical_per_amu12=rows[k])
            for k, nu in enumerate(frequencies_cm1(lam)))
        # THE SETS AT THE NEW MASSES, the rule's on the new modes (§ 4.5):
        # an isotope breaks the symmetry it breaks.
        held = [i for i in range(n) if i not in set(self.free_atom_idxs)]
        sets = degenerate_set_rows(
            degenerate_sets(rows, masses_new, self.positions_ang, held,
                            kinds, cell=cell, species=self.species_labels),
            [m.frequency_cm1 for m in modes])
        # A NEW DIAGONALISATION: its modes are the modes as diagonalised, a
        # turn or an alignment of the old ones no longer theirs.
        return replace(self, modes=modes, masses_amu=masses_new,
                       diagonalised_sets=DegenerateSet.of_rows(sets),
                       combination=None,
                       alignment=None)._at_total(self.frequency_scale)

    def mode_selection(self) -> "ModeSelection":
        """Which modes move, chosen in steps (:class:`ModeSelection`) --
        starting as every real mode."""
        return ModeSelection(self, tuple(m.index_1based for m in self.modes
                                         if not m.has_imag),
                             ("every real mode",))

    def motion(self, chain_or_distribution: Any, *,
               modes: Any = None) -> "Motion":
        """The molecule's motion (`engines/vibration-frames.md` § 3.1): the
        one chain or distribution bound to every real mode -- or to the
        numbers in ``modes``, a list or a :class:`ModeSelection` (its steps
        said and written with the set) -- an open start taking the record's
        temperature, said; its modes in the result's order.  An imaginary
        mode among them is left out, said; none left to move is refused by
        name."""
        chosen_by: Tuple[str, ...] = ()
        if isinstance(modes, ModeSelection):
            if modes.vibration._content != self._content:
                raise ValueError("a mode selection is of the vibration it was "
                                 "made from: v.mode_selection() on this one")
            chosen_by, modes = modes.steps, modes.final()
        asked = ({m.index_1based for m in self.modes} if modes is None
                 else {self.mode(k).index_1based for k in modes})
        imaginary = [m.index_1based for m in self.modes
                     if m.index_1based in asked and m.has_imag]
        moving = [m.index_1based for m in self.modes
                  if m.index_1based in asked and not m.has_imag]
        if not moving:
            raise ValueError("a motion needs a real mode to move: "
                             + ("none were named" if not asked else
                                "every mode named is imaginary"))
        distributions = {k: self.mode(k)._bound(chain_or_distribution,
                                                self.record_temperature_k,
                                                THE_RECORDS)
                         for k in moving}
        first = distributions[moving[0]]
        notes = ((f"the temperature is the record's, "
                  f"{first.temperature_k:g} K",)
                 if first.temperature_from == THE_RECORDS else ())
        return Motion(self, distributions, chain_or_distribution,
                      first.temperature_k, first.temperature_from, notes, (),
                      tuple(imaginary), chosen_by)


def _numbers_words(numbers: Sequence[Any]) -> str:
    """``9``, ``9 and 11``, ``9, 11 and 13``."""
    words = [str(n) for n in numbers]
    return (words[0] if len(words) == 1 else
            ", ".join(words[:-1]) + " and " + words[-1])


@dataclass(frozen=True, eq=False)
class ModeSelection:
    """WHICH MODES MOVE, chosen in steps (`engines/vibration-frames.md`
    § 3.1): it starts as every real mode of ``vibration``
    (:meth:`Vibration.mode_selection`), and each step acts on what the step
    before left, in the order written --

    * ``window(low, high)`` keeps the modes whose frequency, in cm-1, is
      inside ``[low, high]``, either end ``None`` for open -- the rule
      molbuilder's per-mode steps choose by, said in the one wording of a
      window (`spectra.selection`; an imaginary mode's frequency
      negative);
    * ``only(modes)`` keeps, of the modes the steps before left, only those
      listed;
    * ``add(modes)`` puts the modes listed in, ``drop(modes)`` takes them
      out;

    -- and :meth:`final` gives the list, an empty one refused by name.
    ``steps`` the steps in words, which the motion says and the set
    records.  A mode named by a number the result holds none of is refused
    by name (:meth:`Vibration.mode`); an imaginary mode added is left out of
    the motion, said."""
    vibration: "Vibration" = field(repr=False)
    modes: Tuple[int, ...]
    steps: Tuple[str, ...]

    def _numbers(self, modes) -> Tuple[int, ...]:
        """The modes listed, by number -- one number or a list of them; each
        refused by name where the result holds no such mode
        (:meth:`Vibration.mode`), a truth value too."""
        if isinstance(modes, (numbers.Real, np.integer, bool, np.bool_)):
            modes = (modes,)
        return tuple(self.vibration.mode(k).index_1based for k in modes)

    def _then(self, kept, words: str) -> "ModeSelection":
        kept = set(kept)
        return replace(self, modes=tuple(m.index_1based
                                         for m in self.vibration.modes
                                         if m.index_1based in kept),
                       steps=self.steps + (words,))

    def window(self, low_cm1: Optional[float] = None,
               high_cm1: Optional[float] = None) -> "ModeSelection":
        """The modes kept whose frequency is inside ``[low_cm1, high_cm1]``,
        either end ``None`` for open."""
        for end, name in ((low_cm1, "low"), (high_cm1, "high")):
            if end is not None and finite_number(end) is None:
                raise ValueError(f"a window's {name} end is a number of "
                                 f"{_WAVENUMBER_UNIT}, or None for open; got "
                                 f"{given_words(end)}")
        if low_cm1 is not None and high_cm1 is not None and low_cm1 > high_cm1:
            raise ValueError(f"a window's low end is at its high end or "
                             f"below; got {given_words(low_cm1)} and "
                             f"{given_words(high_cm1)}")
        inside = select_modes([m.frequency_cm1 for m in self.vibration.modes],
                              "range", freq_min_cm1=low_cm1,
                              freq_max_cm1=high_cm1)
        # THE WINDOW IN THE ONE WORDING of a window (`spectra.selection`),
        # an open one this step's own words.
        words = frequency_range_words(low_cm1, high_cm1) or "every frequency"
        return self._then((k for k in self.modes if k in set(inside)), words)

    def only(self, modes) -> "ModeSelection":
        """Of the modes the steps before left, only those listed."""
        listed = self._numbers(modes)
        return self._then((k for k in self.modes if k in set(listed)),
                          f"only {modes_words(listed)}")

    def add(self, modes) -> "ModeSelection":
        """The modes listed put in."""
        listed = self._numbers(modes)
        return self._then(set(self.modes) | set(listed),
                          f"{modes_words(listed)} added")

    def drop(self, modes) -> "ModeSelection":
        """The modes listed taken out."""
        listed = self._numbers(modes)
        return self._then(set(self.modes) - set(listed),
                          f"{modes_words(listed)} dropped")

    def final(self) -> List[int]:
        """The modes chosen, in the result's order -- none refused by name:
        nothing would move."""
        if not self.modes:
            raise ValueError("the mode selection holds no mode -- nothing "
                             "would move: " + "; ".join(self.steps))
        return list(self.modes)

    def __repr__(self) -> str:
        return (f"ModeSelection({modes_words(self.modes)}: "
                + "; ".join(self.steps) + ")")


def modes_words(modes: Sequence[int]) -> str:
    """MODES AS A MESSAGE NAMES THEM, by number: ``mode 3``, ``modes 12 and
    13``, ``no mode`` -- the one spelling a selection's steps say and prep's
    probe list says (`validation.spectra`)."""
    modes = list(modes)
    if not modes:
        return "no mode"
    return f"mode{'s' if len(modes) > 1 else ''} {_numbers_words(modes)}"


@dataclass(frozen=True, eq=False)
class Motion:
    """The molecule's motion (`engines/vibration-frames.md` § 3.1): a state
    bound to each mode, by number, in the result's order
    (``distributions``, each a :class:`ModeDistribution`) -- each drawn on
    its own; ``background`` the chain or distribution every mode was bound
    to; ``temperature_k`` its start's temperature and ``temperature_from``
    where it came from (``None`` for a background of none); ``set_apart``
    the modes given a state of their own, said as :attr:`set_apart_modes`;
    ``left_out`` the modes left out as imaginary when it was made;
    ``chosen_by`` the steps that chose the modes; :attr:`said` what the
    motion says -- information, never a decision."""
    vibration: Vibration = field(repr=False)
    distributions: Mapping[int, ModeDistribution]
    background: Any = field(repr=False)
    temperature_k: Optional[float] = None
    temperature_from: Optional[str] = None
    notes: Tuple[str, ...] = field(default=(), repr=False)
    set_apart: Tuple[int, ...] = ()
    left_out: Tuple[int, ...] = field(default=(), repr=False)
    chosen_by: Tuple[str, ...] = field(default=(), repr=False)

    @property
    def background_is_chain(self) -> bool:
        """Whether the background is a chain of steps -- a distribution
        given says neither quantum nor classical."""
        return isinstance(self.background, Chain)

    @property
    def classical(self) -> bool:
        """Whether the background is classical -- a chain whose start is
        the classical bell curve."""
        return self.background_is_chain and self.background.is_classical

    @property
    def background_words(self) -> str:
        """The background in words -- its chain's steps, a temperature taken
        said (*thermal at 300 K, the record's temperature*), or a
        distribution's, said as the person's."""
        b = self.background
        if not self.background_is_chain:
            return _bound_words(None, b, None)
        if b.temperature_open and self.temperature_k is not None:
            b = b.with_temperature(self.temperature_k)
        return b.words_with_source(
            self.temperature_from if self.temperature_from != GIVEN else None)

    @property
    def set_apart_modes(self) -> str:
        """Each mode given a state of its own, in words
        (`engines/vibration-frames.md` § 5.1's ``set_apart_modes``): its
        state and its frequency where it is not its unscaled one -- the
        result's, at the vibration's masses, or its combination's
        (:func:`_frequency_words`); ``""`` when none."""
        return "; ".join(
            f"mode {k}: {self.distributions[k].words}"
            f"{_frequency_words(self.distributions[k].mode)}"
            for k in self.set_apart)

    @property
    def said(self) -> Tuple[str, ...]:
        """Summary sentences: how the modes were chosen (a
        :class:`ModeSelection`'s steps), the modes left out as imaginary and
        still out of the motion, the temperature taken from the record, a
        mode set apart again."""
        out = []
        if self.chosen_by:
            out.append(f"the modes chosen: {'; '.join(self.chosen_by)}")
        out_still = [k for k in self.left_out if k not in self.distributions]
        if out_still:
            out.append(f"{modes_words(out_still)} left out: imaginary, "
                       f"no harmonic state")
        out += list(self.notes)
        return tuple(out)

    def __repr__(self) -> str:
        n = len(self.distributions)
        head = (f"Motion({n} mode{'' if n == 1 else 's'}, "
                f"{self.background_words}"
                + (f"; set apart: {self.set_apart_modes}"
                   if self.set_apart else "") + ")")
        return "\n".join([head] + [f"  {s}" for s in self.said])

    def with_mode(self, number: int, chain_or_distribution: Any) -> "Motion":
        """A new motion with mode ``number`` set apart
        (`engines/vibration-frames.md` § 3.1) -- a chain or a distribution
        bound to it, an open start taking the motion's temperature (the
        record's for a motion of none), said; or a :class:`ModeDistribution`
        of that mode of this vibration already bound -- a mode at a measured
        frequency, ``m.with_frequency(f).bind(...)`` -- taken as it is.  It
        replaces the mode's state; a mode outside the motion is added; set
        apart again, the later call's state, said.  Refused by name: a state
        of another mode or of another vibration."""
        mode = self.vibration.mode(number)
        k = mode.index_1based
        given = chain_or_distribution
        if isinstance(given, ModeDistribution):
            of = given.mode
            if (of.index_1based != k or of.vibration is None
                    or of.vibration._content != self.vibration._content):
                raise ValueError(
                    f"with_mode({k}, ...) takes a state of mode {k} of this "
                    f"vibration; got mode {of.index_1based}'s"
                    + ("" if of.vibration is not None
                       and of.vibration._content == self.vibration._content
                       else " of another vibration"))
            return self._replaced(k, given)
        if self.temperature_k is not None:
            t, source = self.temperature_k, THE_MOTIONS
        else:
            t, source = self.vibration.record_temperature_k, THE_RECORDS
        return self._replaced(k, mode._bound(given, t, source))

    def _replaced(self, k: int, bound: ModeDistribution) -> "Motion":
        """This motion with mode ``k``'s state replaced, its modes in the
        result's order; set apart again, said."""
        notes = list(self.notes)
        if k in self.set_apart:
            notes.append(f"mode {k} set apart again: the later call's state "
                         f"replaces the earlier")
        distributions = dict(self.distributions)
        distributions[k] = bound
        distributions = {m.index_1based: distributions[m.index_1based]
                         for m in self.vibration.modes
                         if m.index_1based in distributions}
        set_apart = self.set_apart + ((k,) if k not in self.set_apart else ())
        return replace(self, distributions=distributions, notes=tuple(notes),
                       set_apart=set_apart)

    def sample(self, n: int, *, seed: int, antithetic: bool,
               start: int = 0) -> "Snapshots":
        """``n`` snapshots of the motion (`engines/vibration-frames.md` § 3.3;
        science § 2c.3): each mode's coordinate drawn from its own state and
        its own stream of ``seed`` -- snapshots ``start`` ... ``start + n -
        1`` of the seed's sequence, so more snapshots later are the same seed
        drawn further, a set of their own.  With
        ``antithetic`` -- the person's choice, no default -- each snapshot is
        followed by its mirror, every ``Q`` negated; ``n`` and ``start`` even
        then, an odd one refused by name."""
        n = whole_number(n, "the number of snapshots", 1)
        start = whole_number(start, "start", 0)
        seed = _checked_seed(seed)
        if not isinstance(antithetic, (bool, np.bool_)):
            raise ValueError(f"antithetic is True or False, the person's "
                             f"choice; got {given_words(antithetic)}")
        antithetic = bool(antithetic)
        if antithetic and (n % 2 or start % 2):
            raise ValueError(
                f"mirrored pairs need an even number of snapshots and an even "
                f"start: n = {n}, start = {start}")
        base_n, base_start = ((n // 2, start // 2) if antithetic
                              else (n, start))
        cols = list(self.distributions)
        base = np.empty((base_n, len(cols)))
        for c, k in enumerate(cols):
            base[:, c] = self.distributions[k].draw(base_n, seed=seed,
                                                    start=base_start)
        if antithetic:
            drawn = np.empty((n, len(cols)))
            drawn[0::2] = base
            drawn[1::2] = -base
        else:
            drawn = base
        q = np.vstack([np.zeros((1, len(cols))), drawn])
        return Snapshots(self, np.array(cols, dtype=int), q, antithetic,
                         seed, start)


@dataclass(frozen=True, eq=False)
class Estimate:
    """A snapshot set's average and its error (`engines/vibration-frames.md`
    § 7; science § 5.5): ``value`` the average over the snapshots,
    ``error`` its standard error, ``n`` the snapshots counted; ``said``
    what was dropped, or why there is no error."""
    value: Any
    error: Any
    n: int
    said: Tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class Parts:
    """A paired set's spread split (science § 5.5): ``even`` the spread of
    the pair means -- the even part's; ``odd`` the spread of the pair
    half-differences -- the odd part's; ``said`` what was dropped."""
    even: Any
    odd: Any
    said: Tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class Snapshots:
    """Snapshots of a motion, standing for the set as written
    (`engines/vibration-frames.md` § 3.3): item ``i`` is frame ``i``, frame
    0 the relaxed geometry at weight 0, the snapshot drawn ``j``-th (from 0)
    frame ``j + 1``; with pairs, frames ``2j + 1`` and ``2j + 2`` the
    ``j``-th pair.  ``mode_index_1based`` the columns' modes, in the result's
    order; ``q_amu12_ang`` each frame's coordinate along each (frames x
    modes); ``antithetic`` whether pairs; ``seed`` the seed the snapshots
    were drawn with and ``start`` the first of its sequence drawn.
    ``motion``
    ``None`` for a set read back without its vibration, or one whose
    recorded motion does not bind again (`vibration_frames.read_frame_set`),
    its analyses whole, its moves from its geometries.  A set read back
    holds its geometries as written, ``written_positions_ang``, and they are
    its geometries (`engines/vibration-frames.md` § 5): its frames made
    again on its motion's modes are compared with them by the reader, never
    put in their place.  A set read back carries ``written_weights``, the weights
    its file states, and ``rows``, its rows as written -- the structure's
    own reader's (`frameset.FrameRows`), which the reader fills and this
    module only stores; both ``None`` on a set made in memory, written or
    not."""
    motion: Optional[Motion] = field(repr=False)
    mode_index_1based: np.ndarray = field(repr=False)
    q_amu12_ang: np.ndarray = field(repr=False)
    antithetic: bool
    seed: int
    start: int
    written_positions_ang: Optional[np.ndarray] = field(default=None,
                                                        repr=False)
    read_said: Tuple[str, ...] = field(default=(), repr=False)
    written_weights: Optional[np.ndarray] = field(default=None, repr=False)
    rows: Optional[Any] = field(default=None, repr=False)

    @property
    def samples(self) -> int:
        """The snapshots, the frames after frame 0."""
        return int(self.q_amu12_ang.shape[0] - 1)

    @property
    def weights(self) -> np.ndarray:
        """Each frame's weight: a set read back, as it stores them
        (``written_weights``); drawn here, as drawn -- 0 for frame 0, then
        ``1/N`` each.  Every analysis of the set's results takes these
        (§ 7), never counting the frames for itself."""
        if self.written_weights is not None:
            return np.asarray(self.written_weights, dtype=float)
        w = np.full(self.q_amu12_ang.shape[0], 1.0 / self.samples)
        w[0] = 0.0
        return w

    @property
    def atom_moves_ang(self) -> np.ndarray:
        """Each frame's every-atom move, ``sum_k Q_k L_k`` (frames x atoms x
        3) -- the displacement map, by the vibration's one rule; read back
        without the vibration, from the geometries as written."""
        if self.motion is None:
            return _moves_from_geometries(self.written_positions_ang)
        return self.motion.vibration._moves(self.mode_index_1based,
                                            self.q_amu12_ang)

    @property
    def positions_ang(self) -> np.ndarray:
        """Each frame's geometry, frame 0 the relaxed one (frames x atoms x
        3): a set read back, the file's as written
        (``written_positions_ang``); drawn here, the relaxed geometry and
        each frame's moves."""
        if self.written_positions_ang is not None:
            return np.asarray(self.written_positions_ang, dtype=float)
        return self.motion.vibration.positions_ang[None] + self.atom_moves_ang

    @property
    def _largest(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.motion is None:
            return _largest_of_geometries(self.written_positions_ang, ())
        return _largest_moves(self.motion.vibration, self.mode_index_1based,
                              self.q_amu12_ang)

    @property
    def max_atom_displacement_ang(self) -> np.ndarray:
        """Each frame's largest single-atom move, Å (frames,)."""
        return self._largest[0]

    @property
    def max_atom_mode_index_1based(self) -> np.ndarray:
        """The mode moving each frame's most-moved atom most -- 0 for a frame
        that moves nothing (frame 0), and for every frame read back without
        the vibration (frames,)."""
        return self._largest[1]

    @property
    def bond_stretches(self) -> Optional[BondStretches]:
        """What the snapshots' straight lines do to each bond
        (`engines/vibration-frames.md` § 3.3, § 4.1): at each snapshot each
        bond's change, its first-order part -- ``sum_k s_k q_k`` over every
        mode the set moves -- and its straight-line stretch, against its
        zero-point width; ``None`` for a set read back without its motion,
        or of a vibration that states no bonds."""
        if self.motion is None or self.motion.vibration.bonds is None:
            return None
        return self.motion.vibration._bond_stretches(
            self.mode_index_1based, self.q_amu12_ang,
            whose="the snapshots' modes", noun="frame", snapshots=True)

    @property
    def said(self) -> Tuple[str, ...]:
        """Summary sentences (`engines/vibration-frames.md` § 3.3): the
        largest single-atom move over the set, its frame and the mode moving
        it, beside each mode's spread -- read against a bond length; the
        bond check's line, the largest straight-line stretch over the set
        against its bond's width, the sentence where it exceeds it (§ 4.1);
        one pair alone, its error having nothing to be taken from."""
        largest = self.max_atom_displacement_ang
        i = int(np.argmax(largest))
        if self.motion is None:
            out = [f"the largest single-atom move is {largest[i]:.4f} "
                   f"{_LENGTH_UNIT}, "
                   f"{frame_words(i, len(largest))}; read without its "
                   f"motion, the modes moving it and their spreads are "
                   f"not known"]
        else:
            spreads = ", ".join(
                f"mode {k} "
                f"{self.motion.distributions[int(k)].spread_amu12_ang:.3g}"
                for k in self.mode_index_1based)
            out = [f"the largest single-atom move is {largest[i]:.4f} "
                   f"{_LENGTH_UNIT}, "
                   f"{frame_words(i, len(largest))}, mode "
                   f"{int(self.max_atom_mode_index_1based[i])} moving it "
                   f"most; each mode's spread ({_Q_UNIT}): {spreads}"]
        bonds = self.bond_stretches
        if bonds is not None and bonds.words:
            out.append(bonds.line)
        if self.antithetic and self.samples == 2:
            out.append("one mirrored pair: its error has nothing to be taken "
                       "from")
        return (*self.read_said, *out)

    def __repr__(self) -> str:
        modes = len(self.mode_index_1based)
        head = (f"Snapshots({self.samples} snapshot"
                f"{'' if self.samples == 1 else 's'} of {modes} "
                f"mode{'' if modes == 1 else 's'}, "
                + ("mirrored pairs" if self.antithetic else "independent")
                + f", seed {self.seed}, start {self.start})")
        return "\n".join([head] + [f"  {s}" for s in self.said])

    # ---- the analyses of a set's results (§ 7) ---------------------------
    def _values(self, values) -> np.ndarray:
        """The snapshots' values, frame 0 left out: one value per frame of the
        set as written, frame 0 first, any trailing axes kept."""
        v = np.asarray(values, dtype=float)
        if v.ndim == 0 or v.shape[0] != self.samples + 1:
            raise ValueError(
                f"one value per frame of the set as written "
                f"({self.samples + 1}, frame 0 first); got "
                f"{_count_words(v)}")
        return v[1:]

    def _units(self, values) -> Tuple[np.ndarray, np.ndarray, int,
                                      List[str]]:
        """The snapshots' values kept and their stored weights -- each
        frame, or with pairs each pair whole, still one value per snapshot
        in the order drawn -- a value missing dropping its snapshot or its
        pair, the rest's weights scaled back to sum 1, both said."""
        x = self._values(values)
        w = self.weights[1:]
        said: List[str] = []
        missing = np.isnan(x.reshape(x.shape[0], -1)).any(axis=1)
        if self.antithetic:
            pair_missing = missing.reshape(-1, 2).any(axis=1)
            if pair_missing.any():
                said.append(f"{int(pair_missing.sum())} pair"
                            f"{'s' if pair_missing.sum() > 1 else ''} left out:"
                            f" a value missing")
            kept = np.repeat(~pair_missing, 2)
        else:
            kept = ~missing
            if missing.any():
                said.append(f"{int(missing.sum())} snapshot"
                            f"{'s' if missing.sum() > 1 else ''} left out: a "
                            f"value missing")
        w = w[kept]
        if not kept.all() and w.size:
            # THE REST'S WEIGHTS, SCALED BACK TO SUM 1: their shares of one
            # another as stored.
            w = w / math.fsum(w)
            said.append("the rest's weights scaled back to sum 1")
        return x[kept], w, int(kept.sum()), said

    def _none_left(self, count: int, said: List[str]) -> None:
        """What is said where fewer than two units are left to take an
        error from."""
        unit = "pair" if self.antithetic else "snapshot"
        if count == 0:
            said.append(f"no {unit} left: every one has a value missing")
        elif count == 1:
            said.append(f"one {unit}: its error has nothing to be taken from")

    def standard_error(self, values) -> Estimate:
        """The average over the snapshots at the set's stored weights and
        its error (science § 5.5) -- ``values`` one per frame of the set as
        written, frame 0 first, any trailing axes kept: for independent
        frames from the frames, for pairs from the pair means, each pair its
        two frames' weight -- at equal weights the frames' spread over
        ``sqrt(N)``, the pair means' over ``sqrt(N/2)``; frame 0, at weight
        0, left out."""
        kept, w, n, said = self._units(values)
        units = (tuple(pair_means(kept, w)) if self.antithetic
                 else (kept, w))
        self._none_left(units[0].shape[0], said)
        value, error = mean_with_error(*units)
        return Estimate(value, error, n, tuple(said))

    def parts(self, values) -> Parts:
        """A paired set's spread split into its even and odd parts (science
        § 5.5): the spread of the pair means, the even part's, and of the
        pair half-differences, the odd part's -- whether pairs helped;
        ``values`` as :meth:`standard_error` takes them.  A set drawn without
        pairs is refused by name."""
        if not self.antithetic:
            raise ValueError("parts split a paired set's spread: this set's "
                             "snapshots were drawn alone, not in mirrored "
                             "pairs")
        kept, w, _, said = self._units(values)
        self._none_left(kept.shape[0] // 2, said)
        even, odd = even_odd_parts(kept, w)
        return Parts(even, odd, tuple(said))


def _frequency_words(mode: "Mode") -> str:
    """A mode's frequency where it is not its unscaled one -- said beside
    it as the result's, or, where the vibration's masses changed a free
    atom's (:meth:`Vibration.with_masses`), as the harmonic one at those
    masses, or, for a mode a turn or an alignment made of several
    (:attr:`Vibration.mode_coefficients`), as its combination's: the result
    states no frequency of such a mode."""
    if mode.result_frequency_cm1 is None:
        return ""
    v = mode.vibration
    at_other_masses = (v is not None
                       and v._free_masses_differ(v.result_masses_amu))
    combined = (v is not None and v.combination is not None
                and np.count_nonzero(v.combination.coefficients[
                    _positions((mode.index_1based,))[0]]) > 1)
    whose = ("the harmonic one at the vibration's masses" if at_other_masses
             else "its combination's unscaled" if combined
             else "the result's")
    return (f"; mode {mode.index_1based} at {mode.frequency_cm1:g} "
            f"{_WAVENUMBER_UNIT}, {whose} {mode.result_frequency_cm1:g}")


__all__ = ["DEFAULT_NODES", "OFFERED_NODES", "PROBE_DERIVED_KEYS",
           "DEGENERATE", "REORDERED", "NOISE", "probe_state", "probe_rule",
           "probe_average", "probe_marks", "probe_derivations", "Probe",
           "node_words", "imaginary_probe_words", "modes_words",
           "thermal_spread_of", "THERMAL_ROW_KEYS", "thermal_row",
           "mode_over_atoms", "largest_move", "most_moving_atom",
           "outermost_move_ang", "outer_nodes_words", "q_for_largest_move",
           "RAMAN_STEP_FORCE_CONSTANT", "RAMAN_STEP_ZERO_POINT", "RAMAN_STEPS",
           "modes_the_step_could_not_take",
           "raman_step_fraction", "raman_step_q", "raman_step_words",
           "atom_moves", "displaced", "coordinate_of", "is_imaginary",
           "projected_on_mode", "zero_point_displacement_ang", "largest_zero_point_move_ang",
           "motion_shares_of", "shares_by", "reduced_mass_amu",
           "force_constant_mdyn_per_ang", "bond_rates", "bond_stretches_of",
           "BondStretches", "Frames", "weights_of_frames",
           "GIVEN", "THE_RECORDS", "THE_MOTIONS", "THE_SETS",
           "ModeDistribution", "Mode", "DegenerateSet", "AlignedMode",
           "degenerate_set_totals",
           "Vibration", "ModeSelection",
           "Motion", "Estimate", "Parts", "Snapshots"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.constants", "molbuilder.oscillator",
                "molbuilder.oscillator_state",
                "molbuilder.sampling", "molbuilder.distribution",
                "molbuilder.spectra.selection",
                "molbuilder.spectra.normal_modes",
                "molbuilder.spectra.activity", "molbuilder.structure",
                "molbuilder.units")
