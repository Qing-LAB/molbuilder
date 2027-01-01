"""THE INFRARED OF THE FREE ATOMS, from a SIESTA force-constant run's charges
(`science/vibrational-optical-response.md` § 2; `engines/vibration.md`
§ 5.10 ②, § 6.6).

MODULE  spectra.infrared (L2; numpy, the result, the structure, and from
        `vibration` the one projection of a derivative onto a mode and the
        degenerate sets with their totals)
ROLE    :func:`infrared_view` -- the ONE derivation of what a person asks of
        the charges a result states (``partial_charges``): for light
        polarized along a direction and a partition, per mode the free
        atoms' dipole change, its infrared strength along that direction, its
        mark at the share asked (`activity.channel_cut`) and the charge the
        mode moves into or out of the free atoms;
        :func:`read_ask` -- the load door's reading of what a person asks
        (direction, partition), by the rules :func:`infrared_view` applies
        to a script's ask too; :func:`asked` -- whether the run asked for
        its infrared, the one reading every surface reads;
        :func:`no_charges_reason` -- why a result carries no infrared, in
        its own facts and its run's state; :func:`infrared_view_of` --
        the one answer to an ask, by where the result's infrared comes from;
        :func:`direction_name`, :func:`direction_words` -- a light's
        direction by its axis, and in the words every view names it by
USED-BY the spectrum viewer's load door and the Results tab's partial, which
        draws the bar's choices from :data:`DIRECTIONS`, the partitions and
        the defaults (`web/blueprints/spectra.py`, `web/blueprints/results.py`;
        `web/spectra.md` § 3.2); a person's script
        (`molbuilder.postprocess.infrared_view`), through
        :func:`infrared_view_of`; the Methods paragraph's infrared sentence
        (`spectra.methods`: the view's source and orientation, its direction
        in its words); the Raman view's direction (`spectra.raman`:
        :func:`direction_name`, :func:`direction_words`)

**The free atoms are the system.**  The atoms the vibration moved are what
the person declared to be calculated; the held atoms are not in the
infrared, and no other set is offered (`web/spectra.md` § 3.2; the user,
2026-10-28).

**Nothing chosen is stored.**  The result holds every atom's charge at every
force-constant step; the direction and the partition are the person's,
asked here and derived on request -- never written into the file
(`engines/vibration.md` § 6.6).

**The direction is applied after the run.**  The field enters only through
``ê · ∂μ/∂Q``: the run gives the whole vector, and every direction is a dot
product of it (§ 2.3 of the method).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from ..constants import DEBYE_E_ANGSTROM
from ..parse.engines.siesta_grammar import charge_partition
from .activity import (CHANNEL_PRESENT_FLOOR_IR_KM_MOL, channel_cut,
                       ir_strength_km_mol, read_share, words_beside)
from ..units import UNIT_ON_A_PAGE, finite_number, given_words
from ..structure import Structure
from .results import (PARTITIONS, PHASE_NOT_REQUESTED, SpectraResults,
                      phases_of)
from ..vibration import (DegenerateSet, degenerate_set_totals,
                         projected_on_mode)

#: The directions a person names by an axis.
DIRECTIONS: Dict[str, Tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
#: The light's direction a view is taken along when the person names none
#: (the user, 2026-10-24: "default to z direction").
DEFAULT_DIRECTION = "z"
#: The partition a view is taken by when the person names none -- Hirshfeld,
#: whose shares change smoothly as the atoms move (the method's § 1a): this
#: view's choice, one of the partitions SIESTA's table holds -- checked at
#: load.
DEFAULT_PARTITION = "hirshfeld"
#: WHY IT IS THE DEFAULT, as the Results tab's note under the table says it
#: (`web/spectra.md` § 3.2) -- beside the choice it gives the reason for.
DEFAULT_PARTITION_WHY = ("its split changes smoothly as the atoms move, "
                         "which the calculation needs")
if DEFAULT_PARTITION not in PARTITIONS:
    raise ValueError(f"the infrared's default partition {DEFAULT_PARTITION!r} "
                      f"is none of SIESTA's table's {PARTITIONS}")
#: HOW A RESULT'S MOLECULE MEETS THE LIGHT, by whether the result holds atoms
#: (the method's § 2.3; the user, 2026-10-24: "if no fix atoms are listed,
#: that means gas phase, and you can keep conventional average, but when we
#: have fixed atoms that means we have rigidity and surface effects"):
#: held -- in one orientation, its strength along the light's direction;
#: free -- tumbling, the strength averaged over orientations, no direction.
ORIENTATION_HELD = "held"
ORIENTATION_FREE = "free"

#: WHERE A RESULT'S INFRARED COMES FROM (:func:`source_of`): SIESTA's
#: charges, the free atoms'; or the dipole change the engine stored whole
#: (PySCF, `engines/vibration.md` § 4.6), the whole system's.
SOURCE_CHARGES = "charges"
SOURCE_DIPOLE = "dipole"
#: The atoms a charges view is of (`web/spectra.md` § 3.2): everything the
#: vibration moved.
FREE_ATOMS_NAME = "the free atoms"
#: The atoms a stored dipole change is of.
WHOLE_SYSTEM_NAME = "the whole system"


class InfraredError(ValueError):
    """The view cannot be derived -- the message names what the result holds
    and what was asked, ready to surface verbatim.  ``key`` names the value
    of the ask it refuses, as an ask sends it -- ``direction`` or
    ``partition`` -- so the load route says which one it was and the page
    puts that one back alone (`web/spectra.md` § 7); ``None`` for a
    refusal of no one value: an ask refused whole, or a view the result
    cannot give."""

    def __init__(self, *args, key: Optional[str] = None):
        super().__init__(*args)
        self.key = key


@dataclass(frozen=True)
class InfraredMode:
    """One mode's infrared, for the direction asked."""
    index_1based: int
    frequency_cm1: float
    has_imag: bool
    #: the atoms' dipole change along the mode, a vector, in e/amu½
    #: (e·Å per amu½·Å)
    dmu_dq_e_per_amu12: Tuple[float, float, float]
    #: ``A(ê)`` -- the integrated absorption for a field along ê, km/mol
    intensity_km_mol: float
    #: ``A(ê)`` over the strongest real mode's; ``None`` when the strongest
    #: is at or below the infrared channel's band floor
    #: (`activity.CHANNEL_PRESENT_FLOOR_IR_KM_MOL`), or with no real mode's
    #: strength -- no band to rank against
    relative: Optional[float]
    #: its mark: ``A(ê)`` above the view's cut, by the one rule at the share
    #: asked (`activity.channel_cut`); ``None`` with no real mode's strength
    #: to judge by
    ir_active: Optional[bool]
    #: the charge the mode moves into or out of the free atoms, e per
    #: amu½·Å --
    #: ``None`` for a stored dipole change, the whole system's, which
    #: exchanges charge with nothing
    charge_moved_e_per_amu12_ang: Optional[float]


@dataclass(frozen=True)
class InfraredView:
    """What :func:`infrared_view` and :func:`dipole_view` answer: the atoms
    it is of (their name and user indices), how the molecule meets the
    light (:func:`orientation_of`)
    and, held, the direction, the partition, the step the derivatives were
    taken at, and every mode's infrared."""
    atoms_label: str
    atoms: Tuple[int, ...]
    #: :data:`SOURCE_CHARGES` or :data:`SOURCE_DIPOLE`
    source: str
    orientation: str
    #: the unit direction, its axis name and its words
    #: (:func:`direction_words`) -- ``None``, ``""`` and ``""`` for a free
    #: molecule, whose strength is the orientation average
    direction: Optional[Tuple[float, float, float]]
    direction_name: str
    direction_words: str
    partition: str
    displacement_ang: float
    modes: Tuple[InfraredMode, ...]
    #: whether the intensities hold a band, and the rule's word for what it
    #: found -- ``None`` with none computed (`activity.ChannelCut.band`):
    #: what the chart's lane draws by
    band: Optional[Dict[str, Any]]
    #: the cut the marks were drawn at, in the views' one shape
    #: (`activity.ChannelCut.stated`): the share asked among it
    cut: Dict[str, Any]
    #: which run the view was read from, where a script named a folder for
    #: it (`postprocess.infrared_view`, `vibration_frames.result_file_of`);
    #: ``()`` where the result itself was named
    said: Tuple[str, ...] = ()
    #: the result's degenerate sets (§ 4.5) -- what
    #: :attr:`degenerate_set_totals` sums over; like ``said``, not on the
    #: wire
    degenerate_sets: Tuple[DegenerateSet, ...] = ()

    @property
    def degenerate_set_totals(self) -> Tuple[Tuple[Tuple[int, ...], float],
                                             ...]:
        """Each degenerate set's intensity, km/mol, its members' summed --
        ``((modes, km/mol), ...)``, the same in every turn of the set, along
        this view's direction or averaged
        (`vibration.degenerate_set_totals`)."""
        return degenerate_set_totals(
            {m.index_1based: m.intensity_km_mol for m in self.modes},
            self.degenerate_sets)

    def to_wire(self) -> Dict[str, Any]:
        """As a page is answered: every field but ``said`` -- the load names
        the result file itself, nothing read in its place -- and the sets
        (a script's, the page draws none), each mode a dict."""
        return {"atoms_label": self.atoms_label, "atoms": list(self.atoms),
                "band": self.band, "cut": dict(self.cut),
                "source": self.source, "orientation": self.orientation,
                "direction": (None if self.direction is None
                              else list(self.direction)),
                "direction_name": self.direction_name,
                "direction_words": self.direction_words,
                "partition": self.partition,
                # THE PARTITION AS EVERY PAGE NAMES IT, SIESTA's table's
                # words (`siesta_grammar.CHARGE_PARTITIONS`); none for a
                # stored dipole change, of no partition.
                "partition_words": (charge_partition(self.partition).method
                                    if self.partition else ""),
                "displacement_ang": self.displacement_ang,
                # EACH STRENGTH WITH ITS WORDS beside it, as the page shows
                # it by its mark (`activity.words_beside`).
                "modes": [{"index_1based": m.index_1based,
                           "frequency_cm1": m.frequency_cm1,
                           "has_imag": m.has_imag,
                           "dmu_dq_e_per_amu12": list(m.dmu_dq_e_per_amu12),
                           "intensity_km_mol": m.intensity_km_mol,
                           **words_beside(m.__dict__, ("intensity_km_mol",)),
                           "relative": m.relative,
                           "ir_active": m.ir_active,
                           "charge_moved_e_per_amu12_ang":
                               m.charge_moved_e_per_amu12_ang}
                          for m in self.modes]}


def _structure_of(result: SpectraResults) -> Structure:
    stated = result.structure_stated()
    if stated is None:
        raise InfraredError("the result states no geometry yet")
    return Structure.from_dict(stated)


def orientation_of(result: SpectraResults) -> str:
    """:data:`ORIENTATION_HELD` where the result holds atoms -- the molecule
    rigid in a junction or on a surface, meeting the light in one
    orientation -- else :data:`ORIENTATION_FREE`: nothing held, a free
    molecule, tumbling."""
    held = int(result.n_atoms_total) > len(result.free_atom_idxs)
    return ORIENTATION_HELD if held else ORIENTATION_FREE


def source_of(result: SpectraResults) -> Optional[str]:
    """Where ``result``'s infrared comes from, by what it states:
    :data:`SOURCE_CHARGES` where it states the force-constant run's charges;
    :data:`SOURCE_DIPOLE` where its modes carry the strength the engine
    computed itself, from the whole system's dipole (PySCF's column);
    ``None`` where it has neither -- a result that keeps no charges, a run
    that computed no infrared."""
    if result.partial_charges is not None:
        return SOURCE_CHARGES
    if any(m.ir_intensity_km_mol is not None for m in result.modes):
        return SOURCE_DIPOLE
    return None


def asked(result: SpectraResults) -> bool:
    """WHETHER THE RUN ASKED FOR ITS INFRARED -- the one reading the load
    door answers and every surface reads (`engines/vibration-siesta-run.md`
    § 8; `web/spectra.md` § 2, § 3), from what the result states.  A result
    that states an infrared (:func:`source_of`) asked for it.  A config that
    states the setting, ``compute_ir`` (PySCF's), says it.  Otherwise the phase
    does: *not requested* is the run's choice, Compute IR off -- any other
    phase, the run asked, and why it carries none is
    :func:`no_charges_reason`'s."""
    if source_of(result) is not None:
        return True
    setting = _setting(result)
    if setting is not None:
        return setting
    return result.phase_ir != PHASE_NOT_REQUESTED


def _setting(result: SpectraResults) -> Optional[bool]:
    """Compute IR as the result's config states it -- a run that computes
    its infrared itself, from the whole system's dipole (PySCF's), states
    the setting; one whose infrared is derived from the charges it keeps
    (SIESTA's) states none: ``None``."""
    setting = (result.config or {}).get("compute_ir")
    return None if setting is None else bool(setting)


def no_charges_reason(result: SpectraResults,
                      run_state: Optional[str]) -> str:
    """Why ``result`` carries no infrared, from its own facts -- where its
    infrared comes from and its `phase_ir` (`engines/vibration.md` § 5.10
    ②) -- and its run's state, ``run_state`` (``None``, none handed).  A
    result whose infrared is the engine's own (:data:`SOURCE_DIPOLE`) needs
    none; one whose infrared is underway or still to come, as the one door
    answers it (`results.phases_of`, `engines/vibration.md` § 4.9), has none
    yet; one whose run asked for no infrared (:func:`asked`) -- Compute IR
    off -- computed none; any other run, stopped before it or ended,
    recorded none, its log saying why."""
    if source_of(result) == SOURCE_DIPOLE:
        return (f"a {result.engine} result: its infrared is its own -- the "
                f"IR column, from its dipole derivatives")
    if phases_of(result, run_state).of("ir").yet:
        return "the run has not computed its infrared yet"
    if not asked(result):
        from ..template import setting_label
        return (f"{setting_label('compute_ir')} was off, so the run computed "
                f"no infrared")
    return "the run recorded none -- its log says why"


def _carries_none(result: SpectraResults, run_state: Optional[str]) -> str:
    """THAT ``result`` CARRIES NO INFRARED, AND WHY -- the one sentence a
    page shows in the bar's place (:func:`infrared_absent`) and a view
    asked of it refuses in (:func:`infrared_view_of`), the reason its own
    facts' and its run's (:func:`no_charges_reason`)."""
    return ("the result carries no infrared: "
            f"{no_charges_reason(result, run_state)}")


def infrared_absent(result: SpectraResults, *,
                    run_state: Optional[str]) -> Optional[str]:
    """What a result that carries no infrared is shown with (`web/spectra.md`
    § 3.2): why, once, from its own facts and its run's state,
    ``run_state`` as :func:`no_charges_reason` takes it
    (:func:`_carries_none`), as a sentence; ``None`` for a result with an
    infrared source (:func:`source_of`)."""
    if source_of(result) is not None:
        return None
    said = _carries_none(result, run_state)
    return f"{said[0].upper()}{said[1:]}."


def _unit(direction: Union[str, Sequence[float]]) -> Tuple[Tuple[float, ...],
                                                           str]:
    if isinstance(direction, str):
        if direction not in DIRECTIONS:
            raise InfraredError(f"the direction is one of "
                                f"{sorted(DIRECTIONS)} or a vector, not "
                                f"{given_words(direction)}", key="direction")
        return DIRECTIONS[direction], direction
    # THREE NUMBERS, EACH BY THE ONE READING OF A NUMBER
    # (`units.finite_number`): a truth value, a text, NaN, an infinity and
    # an integer past every float are none.
    parts = (list(direction) if isinstance(direction, (list, tuple))
             or (isinstance(direction, np.ndarray) and direction.ndim == 1)
             else [])
    numbers = [finite_number(x) for x in parts]
    if len(numbers) != 3 or None in numbers or not any(numbers):
        raise InfraredError(f"the direction is three finite numbers, not "
                            f"all zero -- not "
                            f"{given_words(direction)}", key="direction")
    v = np.asarray(numbers, dtype=float)
    # SCALED FIRST, so neither a huge nor a tiny vector over- or underflows
    # its norm.
    v = v / np.abs(v).max()
    v = v / np.linalg.norm(v)
    unit = tuple(float(x) for x in v)
    # A VECTOR ALONG AN AXIS IS NAMED BY IT, as the axis typed is.
    return unit, next((k for k, d in DIRECTIONS.items() if d == unit), "")


def direction_name(direction: Sequence[float]) -> str:
    """The axis a light's direction lies along, by its name (``x``, ``y``,
    ``z``), or ``""`` for any other -- by the one rule (:func:`_unit`)."""
    return _unit(list(direction))[1]


def direction_words(direction: Union[str, Sequence[float]]) -> str:
    """A LIGHT'S DIRECTION IN WORDS -- the one way every view names it
    (`web/spectra.md` § 3.2: the infrared's, the Raman's; their notes, the
    run summary, the CSV's columns and the Methods paragraph): its axis by
    name (``z``), else the unit vector bracketed, each component to three
    decimals (``(0.707, 0.707, 0)``) -- by the one rule (:func:`_unit`)."""
    unit, name = _unit(direction if isinstance(direction, str)
                       else list(direction))
    if name:
        return name
    # ``+ 0.0`` turns a rounded -0.0 into 0, never said "-0".
    return "(" + ", ".join(f"{round(x, 3) + 0.0:g}" for x in unit) + ")"


def _partition_named(partition: Any) -> str:
    if not isinstance(partition, str) or partition not in PARTITIONS:
        raise InfraredError(f"the partition is one of {list(PARTITIONS)}, "
                            f"not {given_words(partition)}", key="partition")
    return partition


#: The keys an ask may carry.
ASK_KEYS = ("direction", "partition")


def read_ask(raw: Any) -> Dict[str, Any]:
    """WHAT A PERSON ASKS of a result's infrared, as the load door reads it:
    ``{direction, partition}`` -- ``direction`` ``x``, ``y``, ``z`` or three
    numbers not all zero, :data:`DEFAULT_DIRECTION` when unsaid;
    ``partition`` one of :data:`PARTITIONS`, :data:`DEFAULT_PARTITION` when
    unsaid -- by the rules :func:`infrared_view` applies to every ask.
    Refused by name when it is not one -- another key, a value of another
    kind: a malformed ask, which no result could answer (the load door's
    400, `web/web-api.md`) -- the refusal of one value naming it
    (:class:`InfraredError`'s ``key``)."""
    if not isinstance(raw, dict):
        raise InfraredError(f"infrared is {{direction: x, y, z or three "
                            f"numbers, partition: {' or '.join(PARTITIONS)}}}"
                            f" -- not {given_words(raw)}")
    from ..persist import unknown_keys
    said = unknown_keys(raw, ASK_KEYS)
    if said:
        raise InfraredError(f"infrared: {said}")
    direction = raw.get("direction")
    direction = DEFAULT_DIRECTION if direction is None else direction
    _unit(direction)
    partition = raw.get("partition")
    return {"direction": direction,
            "partition": _partition_named(
                DEFAULT_PARTITION if partition is None else partition)}


def infrared_view(result: SpectraResults, *,
                  direction: Union[str, Sequence[float]] = DEFAULT_DIRECTION,
                  partition: str = DEFAULT_PARTITION,
                  activity_share: Optional[float] = None) -> InfraredView:
    """THE INFRARED OF THE FREE ATOMS -- the atoms the vibration moved --
    for light whose field points along ``direction`` (``x``, ``y``, ``z`` or
    a vector), the charges by ``partition`` -- from the result's
    ``partial_charges``, as `science/vibrational-optical-response.md` § 2
    states it:

    * the free atoms' charge and dipole at every force-constant step, the
      dipole about their own centre of mass at equilibrium -- the masses the
      result states -- and at that step's positions --
      the reference geometry with the step's atom moved by its side times
      the step;
    * the central difference over each atom's two sides along each axis;
    * projected on each mode's canonical pattern: ``∂μ/∂Q`` and ``∂q/∂Q``;
    * where the result holds atoms, the molecule meets the light in one
      orientation: ``A(ê) = 3 · IR_KM_MOL_PER_D2_A2_AMU · (ê·∂μ/∂Q in
      D/(Å·amu½))²``; where it holds none, it tumbles, and the strength is
      the orientation average ``IR_KM_MOL_PER_D2_A2_AMU · |∂μ/∂Q|²``, no
      direction (:func:`orientation_of`) -- the direction asked is read and
      not used;
    * ranked against the strongest real mode -- no rank where that is at
      or below the infrared channel's band floor, or where no real mode's
      strength is computed, the rule every strength goes by
      (`engines/vibration.md` § 6.6) -- and marked by that rule at
      ``activity_share`` of it (`activity.read_share`, its default when
      ``None``), the cut stated.

    Refused, by name: a result that states no charges, a partition it does
    not state, a direction that is no direction, a share that is not one."""
    share = read_share(activity_share)
    pc = result.partial_charges
    if pc is None:
        raise InfraredError(f"the result states no charges: "
                            f"{no_charges_reason(result, None)}")
    if _partition_named(partition) not in pc["charges_e"]:
        raise InfraredError(f"the result states {sorted(pc['charges_e'])} "
                            f"charges, not {given_words(partition)}")
    # THE FREE ATOMS in the result's own order -- the canonical pattern's
    # rows follow it.
    free = [int(k) for k in result.free_atom_idxs]
    e, name = _unit(direction)
    e = np.asarray(e, dtype=float)

    structure = _structure_of(result)
    positions = np.asarray(structure.positions, dtype=float)
    q = np.asarray(pc["charges_e"][partition], dtype=float)
    # THE CENTRE OF MASS of the free atoms at equilibrium, a fixed point:
    # where a mode moves charge into or out of them, the dipole change
    # depends on it (the method's § 2.1; the user, 2026-10-24: "center
    # should be mass center").
    masses = result.atoms_weighted(free)[1]
    centre = (masses[:, None] * positions[free]).sum(axis=0) / masses.sum()
    delta = float(pc["displacement_ang"])
    steps = pc["steps"]

    def dipole_and_charge(i: int) -> Tuple[np.ndarray, float]:
        p = positions.copy()
        s = steps[i]
        if s["atom"] is not None:
            p[s["atom"], "xyz".index(s["axis"])] += s["side"] * delta
        qs = q[i, free]
        return ((p[free] - centre) * qs[:, None]).sum(axis=0), float(qs.sum())

    # THE DERIVATIVES PER ATOM AND AXIS -- steps come in -/+ pairs
    # (`siesta_grammar.FC_STEP_PATTERN`, checked when the result was built).
    dmu_dR: Dict[Tuple[int, int], np.ndarray] = {}
    dQ_dR: Dict[Tuple[int, int], float] = {}
    for i in range(1, len(steps), 2):
        (mu_m, Q_m), (mu_p, Q_p) = dipole_and_charge(i), dipole_and_charge(i + 1)
        key = (int(steps[i]["atom"]), "xyz".index(steps[i]["axis"]))
        dmu_dR[key] = (mu_p - mu_m) / (2.0 * delta)
        dQ_dR[key] = (Q_p - Q_m) / (2.0 * delta)
    # OVER THE FREE ATOMS, in the order the modes' rows follow: each atom's
    # derivatives along x, y, z.
    d_mu = np.array([[dmu_dR[(k, b)] for b in range(3)] for k in free])
    d_q = np.array([[dQ_dR[(k, b)] for b in range(3)] for k in free])

    orientation = orientation_of(result)
    rows = []
    for m in result.modes:
        # PROJECTED ON THE MODE'S CANONICAL ROWS, by the one projection
        # (`vibration.projected_on_mode`, `engines/vibration-record.md` § 2).
        L = np.asarray(m.eigenvector_canonical, dtype=float)
        dmu = projected_on_mode(d_mu, L)
        dQ = projected_on_mode(d_q, L)
        rows.append((m, dmu, _strength(orientation, e, dmu * DEBYE_E_ANGSTROM),
                     float(dQ)))
    held = orientation == ORIENTATION_HELD
    modes, band, cut = _modes_of(rows, share)
    return InfraredView(atoms_label=FREE_ATOMS_NAME,
                        atoms=tuple(sorted(free)),
                        source=SOURCE_CHARGES, orientation=orientation,
                        direction=(tuple(float(x) for x in e) if held
                                   else None),
                        direction_name=name if held else "",
                        direction_words=(direction_words(direction) if held
                                         else ""),
                        partition=partition, displacement_ang=delta,
                        modes=modes, band=band, cut=cut,
                        degenerate_sets=DegenerateSet.of_rows(
                            result.degenerate_sets))


def _strength(orientation: str, e: np.ndarray, dmu_debye: np.ndarray) -> float:
    """A mode's strength from its dipole change in D/(Å·amu½): along the
    light's direction for a held molecule, the orientation average for a
    free one (:func:`orientation_of`) -- by the one formula
    (`activity.ir_strength_km_mol`)."""
    return ir_strength_km_mol(
        dmu_debye, e if orientation == ORIENTATION_HELD else None)


#: THE MARK'S WORD, and the unit the cut is said in (`activity.cut_words`).
ACTIVE_WORD = "IR-active"
UNIT_WORDS = UNIT_ON_A_PAGE["km/mol"]


def _modes_of(rows, share: float):
    """``(modes, band, cut)`` -- each mode's infrared from ``(mode, dmu in
    e/amu½, strength, charge moved)``, ranked against the strongest real
    mode and marked at ``share`` of it, whether the intensities hold a band
    with the rule's word for it, and the cut stated -- one cut on the
    infrared band floor (`activity.channel_cut`, `engines/vibration.md`
    § 6.6), no rank where there is no band."""
    strengths = [float(a) for _m, _d, a, _q in rows]
    c = channel_cut(strengths, [not m.has_imag for m, _d, _a, _q in rows],
                    present_floor=CHANNEL_PRESENT_FLOOR_IR_KM_MOL,
                    activity_share=share)
    return tuple(InfraredMode(
        index_1based=int(m.index_1based),
        frequency_cm1=float(m.frequency_cm1), has_imag=bool(m.has_imag),
        dmu_dq_e_per_amu12=tuple(float(x) for x in dmu),
        intensity_km_mol=float(a), relative=rel, ir_active=active,
        charge_moved_e_per_amu12_ang=dQ)
        for (m, dmu, a, dQ), rel, active
        in zip(rows, c.relative(strengths), c.active)
    ), c.band(), c.stated("km_mol", unit=UNIT_WORDS, active_word=ACTIVE_WORD)


def dipole_view(result: SpectraResults, *,
                direction: Union[str, Sequence[float]],
                activity_share: Optional[float] = None) -> InfraredView:
    """THE INFRARED FROM THE DIPOLE CHANGE THE ENGINE STORED WHOLE (PySCF,
    `engines/vibration.md` § 4.6): the whole system's, each mode's
    ``dipole_derivative_d_per_ang_amu12`` read along ``direction`` where the
    result holds atoms, its orientation average where it holds none
    (:func:`orientation_of`) -- the vector the engine writes beside each
    mode's strength (`engines/vibration.md` § 4.6) -- each mode marked at
    ``activity_share`` as :func:`infrared_view` marks it.  Refused, by name,
    where the result's infrared is not the engine's own."""
    share = read_share(activity_share)
    if source_of(result) != SOURCE_DIPOLE:
        raise InfraredError(f"this {result.engine} result's infrared is not "
                            f"the engine's own dipole change")
    e, name = _unit(direction)
    e = np.asarray(e, dtype=float)
    orientation = orientation_of(result)
    rows = []
    for m in result.modes:
        stored = m.dipole_derivative_d_per_ang_amu12
        # A STRENGTH WITHOUT ITS VECTOR has nothing a view is read from.
        if stored is None:
            raise InfraredError(
                f"mode {m.index_1based} states its infrared strength but no "
                f"dipole change (dipole_derivative_d_per_ang_amu12), which "
                f"a view of it is read from")
        v = np.asarray(stored, dtype=float)
        rows.append((m, v / DEBYE_E_ANGSTROM, _strength(orientation, e, v),
                     None))
    held = orientation == ORIENTATION_HELD
    modes, band, cut = _modes_of(rows, share)
    return InfraredView(atoms_label=WHOLE_SYSTEM_NAME,
                        atoms=tuple(range(int(result.n_atoms_total))),
                        source=SOURCE_DIPOLE, orientation=orientation,
                        direction=(tuple(float(x) for x in e) if held
                                   else None),
                        direction_name=name if held else "",
                        direction_words=(direction_words(direction) if held
                                         else ""),
                        partition="", displacement_ang=0.0,
                        modes=modes, band=band, cut=cut,
                        degenerate_sets=DegenerateSet.of_rows(
                            result.degenerate_sets))


def infrared_view_of(result: SpectraResults, *,
                     direction: Union[str, Sequence[float]] = DEFAULT_DIRECTION,
                     partition: str = DEFAULT_PARTITION,
                     activity_share: Optional[float] = None,
                     run_state: Optional[str]) -> InfraredView:
    """THE INFRARED A RESULT ANSWERS FOR AN ASK -- the one door the load
    door and a person's script ask (`engines/vibration.md` § 6.6), by where
    the result's infrared comes from (:func:`source_of`): the charges' --
    the free atoms', by ``partition`` (:func:`infrared_view`); the engine's
    own dipole change -- the whole system's, along ``direction`` where atoms
    are held, its orientation average where none are, of no partition
    (:func:`dipole_view`) -- each mode marked at ``activity_share``.
    Refused, by name: a partition that is none of :data:`PARTITIONS`,
    whichever the result's source -- a dipole view takes none, so a valid
    one goes unused there (`engines/vibration-postprocessing.md` § 3) --
    and a result that carries neither, saying why in its own facts and its
    run's state, ``run_state`` as :func:`no_charges_reason` takes it
    (:func:`_carries_none`)."""
    _partition_named(partition)
    source = source_of(result)
    if source == SOURCE_CHARGES:
        return infrared_view(result, direction=direction, partition=partition,
                             activity_share=activity_share)
    if source == SOURCE_DIPOLE:
        return dipole_view(result, direction=direction,
                           activity_share=activity_share)
    raise InfraredError(_carries_none(result, run_state))


__all__ = ["ASK_KEYS", "DEFAULT_DIRECTION",
           "DEFAULT_PARTITION", "DEFAULT_PARTITION_WHY", "DIRECTIONS",
           "FREE_ATOMS_NAME",
           "ORIENTATION_FREE", "ORIENTATION_HELD", "SOURCE_CHARGES",
           "SOURCE_DIPOLE", "WHOLE_SYSTEM_NAME", "InfraredError",
           "InfraredMode", "InfraredView",
           "asked", "dipole_view", "direction_name", "direction_words",
           "infrared_view",
           "infrared_view_of", "no_charges_reason", "infrared_absent",
           "orientation_of",
           "read_ask", "source_of"]
