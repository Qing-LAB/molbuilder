"""THE VIBRATION RESULT AS STRUCTURED DATA -- ``<label>.spectra.nc``, the
same result the JSON holds, in NetCDF-4 groups (`engines/vibration.md`
§ 6.10, part 5; every name it holds, `model/datafiles.md` § 9.2).

MODULE  spectra.datafile (L2; numpy, netCDF4 and the shared variable record)
ROLE    :func:`write_spectra_data` -- the payload the JSON is written from, as
        the file: every variable stating itself (:class:`ncdata.Var`), each
        value copied from the result at its record key
        (`ncdata.copy_stated`), the scalar blocks' texts, counts, flags and
        records as attributes -- the records by the file's one list,
        :data:`RECORD_ATTRS` (`ncdata.json_attrs`) -- and their numbers as
        variables of no dimension, the structure whole as JSON text beside
        the arrays an analysis reaches for, each group by its own writer;
        :func:`read_spectra_data` -- the
        file back as the payload, which is the file's test;
        :func:`json_sha256_of` -- the sha256 of the JSON it was written with
USED-BY `sidecars.spectra.write_spectra_payload`, the one writer of the
        result, at every write on both engines -- beside the job in both
        bundles (`runwrap.members`); `sidecars.spectra.read_vibration_result`
        and `result_sha256_of`, a person's script pointing at the data file

**The file states itself** (`model/datafiles.md` § 2b): its title, its
schema, the molbuilder that wrote the result, and its source -- the engine
and its version that computed it; every group its title.

**One source, two files.**  The ``.nc`` states the sha256 of the JSON bytes
written with it, which ties each to its pair at every phase's rewrite.  The
JSON stays the result a person reads and the Results tab loads; molbuilder
itself reads the ``.nc`` in its round-trip test, for its atom index map
(`atom_index`), and for a person's script (`postprocess.read_spectra_data`,
`postprocess.vibration` of the data file, its JSON's sha256 the one a frame
set states).

**What was not computed says so once**: a fill value where the JSON has
``null`` (a number's NaN, a text's empty string, an integer's stated fill,
a flag's -1), and the phase and route attributes that already state what
ran -- no second flag beside them.  The equilibrium energy subgroup travels
whole or not at all (§ 6.2), so its total energy (the result's
``scf_energy_eh``) says for all three.

**Nothing is stated twice**: ``/structure`` holds the arrays an analysis
reaches for and ``Structure.to_dict(view=False)`` whole as JSON text --
never a second encoding of the labels, channels or ``info`` by hand
(`model/structure.md` § 2.1), so a field the structure gains later
reaches the ``.nc`` with no edit here.  A key of a block this file does
not know is refused by name -- a fact the writer thinks it saved and this
file would drop -- and its tables state every key the result writes,
checked as it loads against the result's one table of keys
(`spectra.result_keys`) and against what each block's builder writes
(`results.relaxation_block`, `normal_modes.thermo_block` and its grid, a
mode's thermal row, a degenerate set's row).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# TWO WAYS, because this module travels beside the job.
try:                                        # inside molbuilder
    from ..atom_permutation import MAP_KEY, AtomIndexMap
    from ..ncdata import (NC_LOCK, Var, as_bytes, axis_values, checked,
                          coordinate, copy_stated, empty, flag, in_memory,
                          json_attrs, key_of, put_at_key,
                          read_structure_group, read_variables,
                          state, stated, unflag, unjson_attrs, unnumber_attr,
                          write_group, write_structure_group)
    from ..persist import (FLOOR, RESULT_WRITTEN_BY, Family, FileRefused,
                           by_key, file_label, unknown_keys, write_bytes)
    from .derived import THERMAL_KEY
    from .normal_modes import (DEGENERATE_SET_KEYS, THERMO_GRID_KEYS,
                               vibrational_only_thermo)
    from .result_keys import (FORCE_CONSTANTS_KEY,
                              REFUSED_WAY, WRITTEN_KEYS)
    from .results import FAMILY as RESULT_FAMILY, relaxation_block
    from ..vibration import THERMAL_ROW_KEYS, is_imaginary
except ImportError:                         # beside a job, in a bundle
    from atom_permutation import MAP_KEY, AtomIndexMap  # type: ignore[no-redef]
    from ncdata import (NC_LOCK, Var, as_bytes, axis_values, checked,
                        coordinate, copy_stated, empty, flag, in_memory,
                        json_attrs, key_of, put_at_key,
                        read_structure_group, read_variables,
                        state, stated, unflag, unjson_attrs, unnumber_attr,
                        write_group, write_structure_group)
    from persist import (FLOOR,  # type: ignore[no-redef]
                         RESULT_WRITTEN_BY, Family, FileRefused, by_key,
                         file_label, unknown_keys, write_bytes)
    from derived import THERMAL_KEY  # type: ignore[no-redef]
    from normal_modes import (  # type: ignore[no-redef]
        DEGENERATE_SET_KEYS, THERMO_GRID_KEYS, vibrational_only_thermo)
    from result_keys import (  # type: ignore[no-redef]
        FORCE_CONSTANTS_KEY, REFUSED_WAY, WRITTEN_KEYS)
    from results import (  # type: ignore[no-redef]
        FAMILY as RESULT_FAMILY, relaxation_block)
    from vibration import (  # type: ignore[no-redef]
        THERMAL_ROW_KEYS, is_imaginary)

#: Why a key a data file does not state is refused at its write -- this
#: one's and the optical calls' (`spectra.optical_data`).
UNSTATED = (".  A key this data file does not know how to state is refused "
            "rather than dropped")

DATA_SCHEMA = "molbuilder/spectra-data@15"
#: WHAT THE FILE'S READER DECLARES OF IT (`execution/job-contracts.md`
#: § 6.1b), read by the one door (`ncdata.checked`): the result files'
#: floor, its version and its writer stated in its root's attributes.  The
#: rows of what it holds are the result's (`spectra.results.FAMILY`), read
#: on the payload it gives back (:func:`read_spectra_data`).
FAMILY = Family.of(DATA_SCHEMA, stated_in="attrs",
                   written_by_key=RESULT_WRITTEN_BY, oldest=FLOOR,
                   oldest_way=REFUSED_WAY)
#: The fill of an integer attribute that can be not stated.
_INT_FILL = -1


class SpectraDataError(ValueError):
    """The payload does not lay out as this file -- the message names the
    key or shape, ready to surface verbatim."""


class SpectraDataUnreadable(SpectraDataError, FileRefused):
    """A ``<label>.spectra.nc`` read back that is not this file, or one
    below its floor (:data:`FAMILY`): a file its reader cannot read, carrying
    the mark the two edges say (`persist.FileRefused`,
    `execution/job-contracts.md` § 6.1).  The writer's checks carry
    none."""


# --------------------------------------------------------------------- #
#  The scalar blocks -- each key's kind, so a round trip is exact         #
# --------------------------------------------------------------------- #

def _number(name: str, kind: str, units: str, long_name: str,
            definition: str, source: str = "", key: str = "") -> Var:
    """A block's number: a variable of no dimension, NaN where the result
    states none (`model/datafiles.md` § 2) -- ``key`` the block's key it is
    written from, where it is not ``name``."""
    return Var(name, (), kind, units, long_name, definition, source=source,
               key=key)


def _numbers(*numbers: Var) -> Dict[str, Var]:
    """A block table's numbers, each under its record key -- the one its
    variable states (`ncdata.key_of`)."""
    return {key_of(v): v for v in numbers}


#: The top-level scalars, as attributes of the root: ``key -> kind`` --
#: ``text``, ``int``, ``int?`` (nullable), ``flag?``, ``json`` -- or
#: ``(kind, name)`` for one the file names otherwise than the result keys it
#: (`model/datafiles.md` § 2a rule 2), and a number as its variable
#: (:func:`_number`).
_ROOT = {
    "engine": "text", "engine_version": "text",
    "molbuilder_version": "text", "timestamp": "text",
    "n_atoms_total": "int", "methods_text": "text",
    "bibliography_keys": "json",
    "selected_mode_idxs_1based": ("json", "selected_mode_index_1based"),
    "config": "json", "engine_metadata": "json", "runtime_info": "json",
    "phase_frequencies": "text", "phase_relaxation": "text",
    "phase_raman": "text", "phase_ir": "text", "phase_es": "text",
    "ir_route": "text",
    **_numbers(_number(
        "ir_fd_step_ang", "given", "angstrom",
        "the infrared's finite-difference step",
        "each free atom moved by it either way, where the dipole's "
        "derivatives were taken by difference (engines/vibration.md 4.6)")),
    "raman_route": "text",
    **_numbers(_number(
        "raman_fd_step_ang", "given", "angstrom",
        "the Raman's finite-difference step",
        "the one step the polarizability's derivatives were taken over, "
        "where they were taken by difference (engines/vibration.md 4.6); "
        "NaN on SIESTA under the Raman step zero_point_fraction, each mode's "
        "step its own dQ (optical's step)")),
    "hessian_scope": "text", "n_atoms_in_hessian": "int?",
    "hessian_density_fit": "flag?",
    # THE OPTICAL CALLS' CITATION: the data file that holds them.
    "optical": "json",
}
#: The ``relaxation`` block, as ``relaxation_<key>`` attributes and
#: variables.
_RELAXATION = {
    "enabled": "flag?", "already_relaxed": "flag?", "n_steps": "int",
    **_numbers(
        _number("relaxation_max_force_eh_per_bohr", "raw", "Eh/bohr",
                "the largest force component on a free atom",
                "the largest absolute Cartesian component, at the geometry "
                "the Hessian is taken at -- the force the relaxation is "
                "judged by (engines/vibration.md 4.3)",
                source="the engine's forces at that geometry",
                key="max_force_eh_bohr"),
        _number("relaxation_max_force_all_atoms_eh_per_bohr", "raw",
                "Eh/bohr", "the largest force component on any atom",
                "the largest absolute Cartesian component, held atoms "
                "included, at the same geometry",
                source="the engine's forces at that geometry",
                key="max_force_all_atoms_eh_bohr")),
    "converged": "flag?", "warning": "text?", "record": "json",
}
#: The ``thermo`` block but its grid, as attributes and variables of
#: ``/thermo``.
_THERMO = {
    "regime": "text",
    **_numbers(
        _number("temperature_k", "given", "K", "the temperature",
                "the one the headline values are at", key="temperature_K"),
        _number("pressure_atm", "given", "atm", "the pressure",
                "of the gas-phase translational term; NaN where the regime "
                "has none"),
        _number("zpe_eh", "derived", "Eh", "the zero-point energy",
                "the harmonic ZPE"),
        _number("h_eh", "derived", "Eh", "the enthalpy, as the regime sums it",
                "rrho: H at the temperature; vibrational-only: the "
                "vibrational sums above the electronic energy, no kT -- not "
                "an enthalpy, as the note says (engines/vibration.md 4.7)"),
        _number("s_eh_per_k", "derived", "Eh/K", "the entropy",
                "S at the temperature, as the regime defines it",
                key="s_eh_k"),
        _number("g_eh", "derived", "Eh", "the free energy",
                "G = H - T*S at the temperature")),
    "n_modes": "int",
    "n_imag_excluded": "int", "n_rigid_removed": "int", "note": "text",
}
#: The equilibrium's energy, whose absence says the subgroup's (§ 6.2).
_EQUILIBRIUM_ENERGY = _number(
    "total_energy_eh", "raw", "Eh", "the total energy",
    "the converged SCF's total energy, E_SCF, at the equilibrium "
    "geometry; NaN where the engine reports none -- the orbital "
    "energies with it", source="the equilibrium SCF",
    key="scf_energy_eh")
#: ``/equilibrium``'s block: its energy, a variable, and its HOMO's index,
#: an attribute (:data:`_ROOT`'s form).
_EQUILIBRIUM = {
    **_numbers(_EQUILIBRIUM_ENERGY),
    "homo_idx": ("int?", "homo_index"),
}
#: ``/partial_charges``' block: the force-constant step, a variable.
_CHARGES = _numbers(_number(
    "fc_displacement_ang", "given", "angstrom",
    "the force-constant step's displacement",
    "each step but 0 moves its atom by it, either way, along its axis",
    key="displacement_ang"))
#: The thermo grid's curves, each from its key in the grid block -- the
#: block both regimes' grids are assembled by (`normal_modes.thermo_grid`,
#: over `THERMO_GRID_KEYS`, which the table's check reads).
_GRID_CURVES = (
    Var("zpe_eh", ("temperature_k",), "derived", "Eh",
        "the zero-point energy", "the harmonic ZPE at this temperature"),
    Var("u_vib_eh", ("temperature_k",), "derived", "Eh",
        "the vibrational thermal energy",
        "U_vib at this temperature, the zero-point energy excluded"),
    Var("h_eh", ("temperature_k",), "derived", "Eh",
        "the enthalpy, as the regime sums it",
        "at this temperature: rrho H; vibrational-only the vibrational sums "
        "above the electronic energy, not an enthalpy (engines/vibration.md "
        "4.7)"),
    Var("s_eh_per_k", ("temperature_k",), "derived", "Eh/K", "the entropy",
        "S at this temperature, as the regime defines it", key="s_eh_k"),
    Var("g_eh", ("temperature_k",), "derived", "Eh", "the free energy",
        "G = H - T*S at this temperature"),
)
def _encode(kind: str, value):
    """An attribute's value as the file states it -- a record as it is,
    written as JSON text by the file's list (:data:`RECORD_ATTRS`,
    `ncdata.json_attrs`)."""
    if kind in ("text", "text?"):
        return "" if value is None else str(value)
    if kind == "int":
        return int(value)
    if kind == "int?":
        return _INT_FILL if value is None else int(value)
    if kind == "flag?":
        return np.int8(flag(value))
    if kind == "json":
        return value
    raise SpectraDataError(f"no encoding for kind {kind!r}")


def _decode(kind: str, value):
    """An attribute's value back as the result states it -- a record
    already decoded by the file's list (:func:`_attrs_of`)."""
    if kind == "text":
        return str(value)
    if kind == "text?":
        return str(value) or None
    if kind == "int":
        return int(value)
    if kind == "int?":
        v = int(value)
        return None if v == _INT_FILL else v
    if kind == "flag?":
        return unflag(value)
    if kind == "json":
        return value
    raise SpectraDataError(f"no encoding for kind {kind!r}")


def _block_attrs(block: Mapping[str, Any], table: Mapping[str, Any],
                 prefix: str, where: str) -> Dict[str, Any]:
    """``block``'s keys but its numbers as typed attributes, ``prefix +
    key``, a record among them JSON text (:data:`RECORD_ATTRS`); a key the
    table does not know is refused by name."""
    said = unknown_keys(block, table, note=UNSTATED)
    if said:
        raise SpectraDataError(f"{where}: {said}")
    return json_attrs({prefix + _attr_name(k, table[k]):
                       _encode(_kind(table[k]), block[k])
                       for k in block if not isinstance(table[k], Var)},
                      RECORD_ATTRS)


def _kind(entry) -> str:
    """A block table's encoding of an attribute (:data:`_ROOT`)."""
    return entry[0] if isinstance(entry, tuple) else entry


def _attr_name(key: str, entry) -> str:
    """The name the file gives the attribute of result key ``key``."""
    return entry[1] if isinstance(entry, tuple) else key


def _block_numbers(block: Mapping[str, Any], table: Mapping[str, Any]
                   ) -> Tuple[Tuple[Var, ...], Dict[str, np.ndarray]]:
    """``block``'s numbers as their variables and values -- a variable for
    each key the block holds, its value copied at that key
    (`ncdata.copy_stated`), NaN where it is ``null``."""
    held = tuple(v for v in table.values()
                 if isinstance(v, Var) and key_of(v) in block)
    values = _fill(held, {})
    copy_stated(block, held, (), values)
    return held, values


def _block_back(attrs: Mapping[str, Any], held: Mapping[str, Any],
                table: Mapping[str, Any], prefix: str) -> Dict[str, Any]:
    """The block back from a group's attributes and its variables
    ``held`` (`ncdata.read_variables`), each under its result key: a number
    from its variable; an attribute by the name the file gives it
    (:func:`_attr_name`)."""
    out: Dict[str, Any] = {}
    for k, kind in table.items():
        if isinstance(kind, Var):
            if kind.name in held:
                out[k] = unnumber_attr(held[kind.name]["data"])
        elif prefix + _attr_name(k, kind) in attrs:
            out[k] = _decode(_kind(kind), attrs[prefix + _attr_name(k, kind)])
    return out


#: THE ATTRIBUTES THIS FILE HOLDS AS RECORDS (`model/datafiles.md` § 2;
#: § 9.2 marks each **record**): each block table's ``json`` entry, by the
#: name the file gives it -- the root's, the relaxation's -- the thermochemistry
#: grid's ``curves`` and the charges' ``partitions``: the one list they are
#: written as JSON text by (`ncdata.json_attrs`), their reader's
#: ``json`` kind the same entries.
RECORD_ATTRS: Tuple[str, ...] = (
    *(prefix + _attr_name(k, entry)
      for prefix, table in (("", _ROOT), ("relaxation_", _RELAXATION),
                            ("", _THERMO), ("", _EQUILIBRIUM))
      for k, entry in table.items()
      if not isinstance(entry, Var) and _kind(entry) == "json"),
    "curves", "partitions")


def _attrs_of(group) -> Dict[str, Any]:
    """A group's attributes as its writer stated them -- each record of the
    file's list (:data:`RECORD_ATTRS`) the block its JSON text holds
    (`ncdata.unjson_attrs`), every other as the file holds it."""
    return unjson_attrs({k: group.getncattr(k) for k in group.ncattrs()},
                        RECORD_ATTRS)


# --------------------------------------------------------------------- #
#  The variables                                                          #
# --------------------------------------------------------------------- #

#: What each force-constant step states of itself -- the atom, the axis and
#: the side, each at the step's own key.
_STEP_VARS = (
    Var("displaced_atom", ("fc_step",), "given", "1",
        "the atom the step displaces",
        "its user index, from 0; -1 at step 0, which displaces none",
        dtype="i4", fill=-1, atom_index=True, key="atom"),
    Var("displaced_axis", ("fc_step",), "given", "",
        "the axis the step displaces along",
        "x, y or z; empty at step 0", dtype=str, key="axis"),
    Var("displaced_side", ("fc_step",), "given", "1",
        "the side of the displacement",
        "-1 or +1, the step fc_displacement_ang along the axis; 0 at "
        "step 0",
        dtype="i4", key="side"),
)


def _partial_charge_vars(partitions: Sequence[str]) -> Tuple[Var, ...]:
    """``/partial_charges`` -- the force-constant run's charges
    (`engines/vibration.md` § 5.10 ②): the steps, and every atom's charge at
    each, one variable per partition the result states."""
    return (
        Var("fc_step", ("fc_step",), "coordinate", "1",
            "the force-constant step",
            "from 0: 0 the reference geometry, then each displacement in "
            "SIESTA's order (engines/vibration.md 5.4)", dtype="i4"),
        coordinate("atom"),
        *_STEP_VARS,
        *_charge_vars(partitions),
    )


def _charge_vars(partitions: Sequence[str]) -> Tuple[Var, ...]:
    """Every atom's charge at each force-constant step, one variable per
    partition the result states, each at its partition's key."""
    return tuple(
        Var(f"{name}_charge_e", ("fc_step", "atom"), "raw", "e",
            f"the atom's {name.capitalize()} charge",
            "its valence charge less the electrons the partition gives "
            "it -- positive where electrons left it -- at each step",
            source=f"the run's output, its {name.capitalize()} Atomic "
                   f"Populations blocks", key=f"charges_e.{name}")
        for name in partitions)


def _equilibrium_vars() -> Tuple[Var, ...]:
    """``/equilibrium``'s orbital energies -- its energy and HOMO are its
    block's (:data:`_EQUILIBRIUM`)."""
    return (Var("mo", ("mo",), "coordinate", "1", "the orbital's index",
                "from 0, ascending energy", dtype="i4"),
            Var("mo_energy_eh", ("mo",), "raw", "Eh", "the orbital energies",
                "every MO energy at the equilibrium SCF, ascending",
                source="the equilibrium SCF", key="mo_energies_eh"),)


def _polarizability_vars() -> Tuple[Var, ...]:
    """``/equilibrium``'s static polarizability
    `engines/vibration.md` § 4.6, § 6.2): a tensor over the induced dipole's
    component and the field's, the second an axis of its own -- a variable
    never runs over one axis twice (`model/datafiles.md` § 2a rule 1)."""
    return (coordinate("xyz"), coordinate("field_xyz"),
            Var("polarizability_ang3", ("xyz", "field_xyz"), "raw",
                "angstrom^3", "the static polarizability",
                "alpha_ij: the dipole induced along i by a unit static field "
                "along j, as a polarizability volume -- PySCF's coupled-"
                "perturbed polarizability at the run's geometry, where its "
                "Raman ran (engines/vibration.md 4.6); NaN otherwise",
                source="PySCF's polarizability at the equilibrium",
                key="polarizability_ang3"))


def _mode_vars() -> Tuple[Var, ...]:
    return (
        coordinate("mode"),
        coordinate("xyz"),
        coordinate("field_xyz"),
        Var("removed", ("removed",), "coordinate", "1",
            "the removed motion's index", "from 0", dtype="i4"),
        Var("frequency_cm1", ("mode",), "derived", "cm-1", "the frequency",
            "the harmonic frequency; negative for an imaginary mode"),
        Var("free_atom", ("free_atom",), "coordinate", "1",
            "which atom each row is",
            "the 0-based atom index, in the user order, of each free-atom "
            "row of the eigenvectors (free_atom_idxs) -- counting by the "
            "file's atom index map, in /structure", dtype="i4",
            atom_index=True),
        Var("eigenvector_canonical_per_amu12", ("mode", "free_atom", "xyz"),
            "derived", "amu^-1/2", "the Cartesian eigenvector",
            "normalised so that the sum over atoms of m |L|^2 is 1, m in "
            "amu: the form intensities and amplitudes pair with "
            "(engines/vibration.md 6.3)", key="eigenvector_canonical"),
        Var("eigenvector_display", ("mode", "free_atom", "xyz"), "derived",
            "1", "the eigenvector for drawing",
            "scaled so its largest absolute Cartesian component is 1 "
            "(engines/vibration.md 6.3)"),
        Var("zero_point_amplitude_amu12_ang", ("mode",), "derived",
            "amu^1/2 angstrom", "the zero-point amplitude",
            "sqrt(hbar / (2 omega)) in mass-weighted coordinates "
            "(engines/vibration.md 6.6); NaN for an imaginary mode"),
        Var("zero_point_displacement_ang", ("mode", "free_atom", "xyz"),
            "derived", "angstrom", "the zero-point displacement",
            "each atom's displacement at the zero-point amplitude "
            "(engines/vibration.md 6.6); NaN for an imaginary mode"),
        Var("ir_intensity_km_per_mol", ("mode",), "derived", "km/mol",
            "the IR intensity", "the orientation average of |dmu/dQ|^2, "
            "in km/mol (constants.IR_KM_MOL_PER_D2_A2_AMU; "
            "engines/vibration.md 4.6); NaN where not computed",
            key="ir_intensity_km_mol"),
        Var("raman_activity_ang4_per_amu", ("mode",), "derived",
            "angstrom^4/amu", "the Raman activity",
            "Placzek's orientation-averaged activity "
            "45 a'^2 + 7 gamma'^2 from the polarizability's derivatives "
            "along the mode (engines/vibration.md 4.6); NaN where not "
            "computed", key="raman_activity_a4_amu"),
        Var("dipole_derivative_d_per_ang_amu12", ("mode", "xyz"), "derived",
            "D/(angstrom amu^1/2)", "the dipole change along the mode",
            "dmu/dQ: the engine's dipole derivatives dmu/dR projected on "
            "the canonical eigenvector -- the vector the IR intensity is "
            "the orientation average of (engines/vibration.md § 4.6); NaN "
            "where none was kept"),
        Var("polarizability_derivative_ang2_per_amu12",
            ("mode", "xyz", "field_xyz"), "derived",
            "angstrom^2/amu^1/2", "the polarizability change along the mode",
            "dalpha/dQ: the polarizability's derivatives dalpha/dR "
            "projected on the canonical eigenvector -- the tensor the Raman "
            "activity is Placzek's invariant of (engines/vibration.md "
            "§ 4.6, § 6.3); NaN where none was kept"),
        Var("ir_active", ("mode",), "derived", "1", "whether IR active",
            "the activity class's IR verdict, at the default share "
            "(engines/vibration.md 6.6); -1 where not computed",
            dtype="i1", flag=True),
        Var("raman_active", ("mode",), "derived", "1", "whether Raman active",
            "the activity class's Raman verdict, at the default share "
            "(engines/vibration.md 6.6); -1 where not computed",
            dtype="i1", flag=True),
        Var("activity_class", ("mode",), "derived", "", "the activity class",
            "the whole-run judgement (engines/vibration.md 6.6): both, "
            "ir-only, raman-only, silent, or partial -- a channel not "
            "computed, so the mode cannot be placed", dtype=str),
        Var("has_imag", ("mode",), "derived", "1", "whether imaginary",
            "1 for an imaginary frequency", dtype="i1", flag=True),
        Var("motion_share", ("mode", "free_atom"), "derived", "1",
            "each free atom's share of the motion",
            "m_A |L_A|^2 over its sum across the free atoms -- the kinetic "
            "energy's share, the same at every phase, summing to 1 "
            "(engines/vibration.md § 6.11, part 3)"),
        Var("largest_zero_point_move_ang", ("mode",), "derived", "angstrom",
            "the largest zero-point move",
            "the largest single atom's move at the zero-point amplitude "
            "(engines/vibration.md § 6.11, part 3); NaN for an imaginary mode"),
        Var("reduced_mass_amu", ("mode",), "derived", "amu",
            "the reduced mass",
            "Gaussian's convention, 1 over the sum across the atoms of "
            "|L|^2 of the canonical eigenvector (engines/vibration.md "
            "§ 6.11, part 3); NaN for a mode with no motion"),
        Var("force_constant_mdyn_per_ang", ("mode",), "derived",
            "mdyn/angstrom", "the force constant",
            "Gaussian's convention, the reduced mass times omega^2 -- "
            "positive for an imaginary mode, as Gaussian prints it "
            "(engines/vibration.md § 6.11, part 3); NaN for a mode with no "
            "motion"),
        Var("removed_motion", ("removed", "free_atom", "xyz"), "derived", "1",
            "a removed whole-body motion",
            "an orthonormal Cartesian pattern over the free atoms removed "
            "before diagonalising (removed_motions.patterns)",
            key="removed_motions.patterns"),
    )


def _force_constant_vars() -> Tuple[Var, ...]:
    """``/modes``' force constants (`engines/vibration.md`
    § 6.10, part 5): the block over the free atoms' coordinates, its columns
    two axes of their own -- a variable never runs over one axis twice
    (`model/datafiles.md` § 2a rule 1)."""
    return (
        Var("force_free_atom", ("force_free_atom",), "coordinate", "1",
            "which atom each force constants' column is",
            "the free atoms again, as the atoms a force acts on, in "
            "free_atom's order -- their user indices, from 0, counting by "
            "the file's atom index map, in /structure", dtype="i4",
            atom_index=True),
        coordinate("force_xyz"),
        Var(FORCE_CONSTANTS_KEY,
            ("free_atom", "xyz", "force_free_atom", "force_xyz"), "derived",
            "Eh/bohr^2", "the force constants",
            "the free-free block of the Hessian the modes are diagonalised "
            "from, d2E/dR_(a alpha) dR_(b beta) = -dF_(b beta)/dR_(a alpha): "
            "how the force on free atom b along beta changes when free atom "
            "a moves along alpha, its sign reversed -- as the route handed "
            "the one harmonic path: PySCF's analytic second derivatives as "
            "returned, symmetric to the engine's precision -- take their "
            "symmetric part before diagonalising, as the one path does; "
            "SIESTA's central differences of its forces, symmetrised and "
            "converted (engines/vibration.md 4.5, 6.2); NaN before the "
            "modes exist"),
    )


def _thermal_vars() -> Tuple[Var, ...]:
    """``/modes/thermal``'s variables (`engines/vibration.md` § 6.11, part 5):
    the ``mode`` coordinate repeated, a group stating its own axes, and its
    own ``temperature_k`` axis -- so the probe's group inherits none."""
    return (
        coordinate("mode"),
        Var("temperature_k", ("temperature_k",), "coordinate", "K",
            "the temperature",
            "each of the modes' own temperatures, as the result states "
            "them (engines/vibration.md § 6.11, part 3)"),
        Var("thermal_spread_amu12_ang", ("mode", "temperature_k"), "derived",
            "amu^1/2 angstrom", "the thermal spread",
            "Q_zp sqrt(2n + 1), the r.m.s. coordinate at the temperature "
            "(science/vibrational-averaging.md 2); NaN for an imaginary "
            "mode"),
        Var("mean_quanta", ("mode", "temperature_k"), "derived", "1",
            "the mean quanta",
            "Bose and Einstein's 1 / (exp(hbar omega / k_B T) - 1) "
            "(science/vibrational-averaging.md 2a); NaN for an imaginary "
            "mode"),
    )


def _es_vars() -> Tuple[Var, ...]:
    """``/modes/electronic_structure`` -- the probe's node record
    (`engines/vibration.md` § 6.11, part 4): per probed mode, its state, its
    nodes and weights, the SCF energy and the orbital window at each node,
    each orbital's partner, average, shift and mark, the SCF's tolerances."""
    return (
        Var("probed_mode", ("probed_mode",), "coordinate", "1",
            "the probed mode", "the 1-based index of the mode this row is of",
            dtype="i4"),
        Var("node", ("node",), "coordinate", "1", "a node of the mode's state",
            "from 0 in the set's order: 0 the equilibrium, then +q1, -q1, "
            "+q2, ... (engines/vibration.md § 6.11, part 4)", dtype="i4"),
        Var("window", ("window",), "coordinate", "1",
            "the orbital's place in the window", "from 0, ascending energy",
            dtype="i4"),
        Var("homo_index_in_window", ("probed_mode",), "given", "1",
            "the HOMO's index in the window",
            "0-based index of the HOMO among the window's orbitals",
            dtype="i4"),
        Var("state", ("probed_mode",), "given", "",
            "the state the nodes are of",
            "its record: the chain, its temperature and where it came from "
            "(engines/vibration.md § 6.11, part 4)", dtype=str, json=True),
        Var("q_amu12_ang", ("probed_mode", "node"), "derived",
            "amu^1/2 angstrom", "the node's coordinate along the mode",
            "the state's Gauss rule in the set's order (vibration.probe_rule)"),
        Var("weights", ("probed_mode", "node"), "derived", "1",
            "the node's weight", "its share of the state's average, the "
            "nodes' summing to 1"),
        Var("total_energy_eh", ("probed_mode", "node"), "raw", "Eh",
            "the total energy at the node",
            "E_SCF at the node; NaN where its SCF failed (did not "
            "converge, or stopped)",
            source="the probe's SCFs", key="scf_energies_eh"),
        Var("mo_energy_eh", ("probed_mode", "node", "window"), "raw", "Eh",
            "the orbital energies at the node",
            "the orbital window's energies, ascending, around that "
            "geometry's own HOMO; NaN at a node whose SCF failed (did not "
            "converge, or stopped)",
            source="the probe's SCFs", key="mo_energies_eh"),
        Var("orbital_match", ("probed_mode", "node", "window"), "derived",
            "1", "the orbital's equilibrium partner",
            "the equilibrium orbital it overlaps most, its place in the "
            "window; -1 outside the window or at a node whose SCF failed "
            "(did not converge, or stopped)", dtype="i4", fill=-1),
        Var("average_eh", ("probed_mode", "window"), "derived", "Eh",
            "the orbital's average over the state",
            "sum over the nodes of weight times energy; NaN where a node "
            "failed"),
        Var("shift_eh", ("probed_mode", "window"), "derived", "Eh",
            "the orbital's shift over the state",
            "its average less its equilibrium energy; NaN where a node "
            "failed"),
        Var("marks", ("probed_mode", "window"), "derived", "",
            "the orbital's mark",
            "degenerate, reordered or noise (engines/vibration.md § 6.11, "
            "part 4); "
            "empty for none", dtype=str),
        Var("scf_conv_tol_eh", ("probed_mode",), "given", "Eh",
            "the SCF's energy tolerance", "conv_tol, read off the solver",
            key="scf_conv_tol"),
        Var("scf_conv_tol_grad_eh", ("probed_mode",), "given", "Eh",
            "the SCF's orbital-gradient tolerance",
            "conv_tol_grad, read off the solver; sqrt(conv_tol) where none "
            "was set", key="scf_conv_tol_grad"),
    )


#: The thermo grid's axis, from its key in the grid block.
_GRID_TEMPERATURE = Var(
    "temperature_k", ("temperature_k",), "coordinate", "K", "the temperature",
    "each temperature the curves are drawn at", key="temperatures_K")


def _grid_vars() -> Tuple[Var, ...]:
    return (_GRID_TEMPERATURE, *_GRID_CURVES)


# --------------------------------------------------------------------- #
#  Write                                                                  #
# --------------------------------------------------------------------- #

def _fill(variables: Sequence[Var], dims: Mapping[str, int]
          ) -> Dict[str, np.ndarray]:
    return {v.name: empty(v, dims) for v in variables}


def write_spectra_data(payload: Mapping[str, Any], path, *,
                       json_sha256: str, label: str) -> Path:
    """``payload`` -- the result as the JSON is written from, its modes'
    derived values stated -- written to ``path`` as the data file, through
    the one atomic writer (`persist.write_bytes`); returns the path.
    ``json_sha256`` ties the file to the JSON written with it.  Each group
    by its own writer, in the file's order; every value a block, a mode or
    a probe states copied at its record key (`ncdata.copy_stated`), every
    attribute holding a record written by the file's list
    (:data:`RECORD_ATTRS`)."""
    p = Path(path)
    _refuse_unstated(payload, "result", "the result")
    n_atoms = int(payload["n_atoms_total"])
    modes = list(payload.get("modes") or ())
    eq = dict(payload.get("equilibrium") or {})

    # ONE NETCDF ACCESS AT A TIME IN THE PROCESS (`ncdata.NC_LOCK`).
    with NC_LOCK:
        ds = in_memory(p.name)
        _write_root(ds, payload, json_sha256=json_sha256, label=label)
        # /structure -- the arrays an analysis reaches for, and the structure
        # whole as its one serialiser states it; THE ATOM AXIS AS ITS MAP
        # (`model/overview.md` § 2.2b): the result's own, listed by user
        # index.
        if MAP_KEY not in payload:
            raise SpectraDataError(
                "the result states no atom_index_map: its data file says "
                "which index its atoms are listed by")
        atoms = AtomIndexMap.from_dict(payload[MAP_KEY],
                                       n_atoms=n_atoms,
                                       source="the result's atom_index_map")
        write_structure_group(ds, payload.get("structure"), atoms,
                              geometry="the geometry the vibration is "
                                       "about",
                              masses=eq.get("masses_amu"),
                              held=payload.get("frozen_atom_idxs") or (),
                              for_spectrum=True)
        _write_equilibrium(ds, eq)
        g = _write_modes(ds, payload, modes)
        _write_thermal(g, payload.get(THERMAL_KEY) or {}, modes)
        _write_probe(g, modes)
        _write_sets(g, payload.get("degenerate_sets") or ())
        _write_thermo(ds, dict(payload.get("thermo") or {}))
        _write_charges(ds, payload.get("partial_charges"), atoms, n_atoms)
        data = as_bytes(ds)
    write_bytes(p, data)
    return p


def _write_root(ds, payload: Mapping[str, Any], *, json_sha256: str,
                label: str) -> None:
    """``/``: the file's own statement (`ncdata.state`), the result's scalar
    blocks -- the root's and the relaxation's -- their texts, counts, flags
    and records as attributes and their numbers as variables of no
    dimension, and the count of the motions removed."""
    top = {k: payload[k] for k in _ROOT if k in payload}
    relaxation = dict(payload.get("relaxation") or {})
    removed = dict(payload.get("removed_motions") or {})
    state(ds, title=f"the vibrational analysis of {label}: its normal "
                    f"modes, their strengths, its thermochemistry and "
                    f"the geometry it is about -- the result the JSON "
                    f"beside it holds, its bytes' sha256 json_sha256",
          schema=DATA_SCHEMA,
          molbuilder_version=str(payload.get("molbuilder_version") or ""),
          engine=str(payload.get("engine") or ""),
          engine_version=str(payload.get("engine_version") or ""))
    attrs: Dict[str, Any] = {
        "json_sha256": str(json_sha256),
        "spectra_schema_version": int(payload["schema_version"]),
        "label": str(label),
        **{k: v for k, v in _block_attrs(top, _ROOT, "",
                                          "the result").items()
           if k not in ds.ncattrs()},
        **_block_attrs(relaxation, _RELAXATION, "relaxation_",
                       "the relaxation block"),
    }
    if "count" in removed:
        attrs["removed_motions_count"] = int(removed["count"])
    ds.setncatts(attrs)
    numbers, values = _block_numbers(top, _ROOT)
    more, more_values = _block_numbers(relaxation, _RELAXATION)
    write_group(ds, {}, numbers + more, {**values, **more_values})


def _write_equilibrium(ds, eq: Mapping[str, Any]) -> None:
    """``/equilibrium`` -- the energy subgroup, whole or not at all (§ 6.2):
    its energy and HOMO's index, and every orbital's energy."""
    g = ds.createGroup("equilibrium")
    _refuse_unstated(eq, "equilibrium", "the equilibrium")
    block = {k: eq.get(k) for k in _EQUILIBRIUM}
    g.setncatts(_block_attrs(block, _EQUILIBRIUM, "", "the equilibrium"))
    numbers, held = _block_numbers(block, _EQUILIBRIUM)
    orbitals = _equilibrium_vars()
    # THE STATIC POLARIZABILITY, its variable and its two axes -- the file's
    # table of them (:data:`POLARIZABILITY_VARS`).
    tensor = tuple(POLARIZABILITY_VARS)
    dims = {"mo": len(stated(eq, orbitals[1]) or ()), "xyz": 3,
            "field_xyz": 3}
    values = {**_fill(numbers + orbitals + tensor, dims), **held}
    values["mo"][:] = np.arange(dims["mo"])
    for axis in ("xyz", "field_xyz"):
        values[axis][:] = axis_values(axis, 3)
    copy_stated(eq, orbitals[1:] + tensor[2:], (), values)
    write_group(g, dims, numbers + orbitals + tensor, values,
                title="the equilibrium SCF: its energy, its orbital "
                      "energies and the HOMO's index (homo_index, from "
                      "0; -1 where not stated); and the static "
                      "polarizability at the geometry, where the run "
                      "computed one")


#: WHAT A MODE STATES OF ITSELF -- every variable along ``mode`` but its
#: axis, each at the mode's key (`ncdata.copy_stated`).
_MODE_STATED = tuple(v for v in _mode_vars()
                     if v.dims[:1] == ("mode",) and v.kind != "coordinate")


def _write_modes(ds, payload: Mapping[str, Any], modes: Sequence[Mapping]):
    """``/modes`` -- each mode's frequency, eigenvectors, zero-point motion,
    strengths, activity and mechanics, and the whole-body motions removed;
    returns the group, which the thermal rows and the probe go below."""
    g = ds.createGroup("modes")
    free = [int(i) for i in payload["free_atom_idxs"]]
    patterns = stated(payload, MODE["removed_motion"]) or ()
    # THE FORCE CONSTANTS, their variable and their two axes -- the file's
    # table of them (:data:`FORCE_CONSTANT_VARS`).
    fc = tuple(FORCE_CONSTANT_VARS)
    dims = {"mode": len(modes), "free_atom": len(free),
            "removed": len(patterns), "xyz": 3, "field_xyz": 3,
            "force_free_atom": len(free), "force_xyz": 3}
    vars_ = tuple(MODE_VARS) + fc
    values = _fill(vars_, dims)
    values["free_atom"][:] = free
    values["xyz"][:] = axis_values("xyz", 3)
    values["field_xyz"][:] = axis_values("field_xyz", 3)
    values["removed"][:] = np.arange(len(patterns))
    values["force_free_atom"][:] = free
    values["force_xyz"][:] = axis_values("force_xyz", 3)
    copy_stated(payload, (MODE["removed_motion"],
                          *(v for v in fc if v.kind != "coordinate")),
                (), values)
    for k, m in enumerate(modes):
        _refuse_unstated(m, "mode", f"mode {m.get('index_1based')}")
        values["mode"][k] = int(m["index_1based"])
        copy_stated(m, _MODE_STATED, (k,), values)
    write_group(g, dims, vars_, values,
                title="the normal modes: each one's frequency, "
                      "eigenvectors, zero-point motion, strengths, "
                      "activity and mechanics, the whole-body motions "
                      "removed before diagonalising, and the force "
                      "constants they are diagonalised from")
    return g


def _set_vars() -> Tuple[Var, ...]:
    """``/modes/degenerate_sets`` -- the modes of one frequency, by the
    structure's symmetry (`engines/vibration.md` § 4.5, § 6.2): per set, its
    members' numbers, their mean frequency and their spread."""
    return (
        Var("degenerate_set", ("degenerate_set",), "coordinate", "1",
            "a degenerate set", "the set's index, from 0, in the order of "
            "its first mode", dtype="i4"),
        Var("set_member", ("set_member",), "coordinate", "1",
            "a mode's place in its set", "from 0, in the order of the "
            "set's modes' numbers", dtype="i4"),
        Var("member_mode", ("degenerate_set", "set_member"), "derived", "1",
            "the set's modes", "each member's 1-based mode number, "
            "ascending; -1 past the set's own size (engines/vibration.md "
            "§ 4.5)", dtype="i4", fill=-1, key="modes"),
        Var("frequency_cm1", ("degenerate_set",), "derived", "cm-1",
            "the set's frequency", "its members' mean frequency"),
        Var("spread_cm1", ("degenerate_set",), "derived", "cm-1",
            "the set's spread", "its members' highest frequency less their "
            "lowest"),
    )


def _write_sets(g, sets: Sequence[Mapping[str, Any]]) -> None:
    """``/modes/degenerate_sets`` -- one row per set (§ 4.5), always
    written, no row where the structure has none."""
    vars_ = _set_vars()
    members, rest = vars_[2], vars_[3:]
    size = max((len(x[key_of(members)]) for x in sets), default=0)
    dims = {"degenerate_set": len(sets), "set_member": size}
    values = _fill(vars_, dims)
    values["degenerate_set"][:] = np.arange(len(sets))
    values["set_member"][:] = np.arange(size)
    for k, x in enumerate(sets):
        said = unknown_keys(x, [key_of(v) for v in vars_[2:]], note=UNSTATED)
        if said:
            raise SpectraDataError(f"the degenerate set {k + 1}: {said}")
        row = [int(i) for i in x[key_of(members)]]
        values[members.name][k, :len(row)] = row
        for v in rest:
            values[v.name][k] = float(x[key_of(v)])
    write_group(g.createGroup("degenerate_sets"), dims, vars_, values,
                title="the modes of one frequency, by the structure's "
                      "symmetry: each set's modes, their mean frequency "
                      "and their spread")


def _sets_back(group) -> List[Dict[str, Any]]:
    """``/modes/degenerate_sets`` back as the result states them."""
    sv = read_variables(group)
    vars_ = _set_vars()
    members, rest = vars_[2], vars_[3:]
    rows = np.asarray(sv[members.name]["data"], dtype=int)
    return [{key_of(members): [int(i) for i in rows[k] if i > 0],
             **{key_of(v): float(sv[v.name]["data"][k]) for v in rest}}
            for k in range(rows.shape[0])]


def _write_thermal(g, thermal: Mapping[str, Any],
                   modes: Sequence[Mapping]) -> None:
    """``/modes/thermal`` -- each mode's spread and mean quanta at the modes'
    own temperatures (§ 6.11, part 5), a group of its own axes; always written,
    no mode on it before the modes exist (§ 6.5); an imaginary mode's row
    ``null``, its fill."""
    tvars = _thermal_vars()
    said = unknown_keys(thermal, [key_of(v) for v in tvars[1:]],
                        note=UNSTATED)
    if said:
        raise SpectraDataError(f"the modes' thermal block: {said}")
    temperature = tvars[1]
    tdims = {"mode": len(modes),
             "temperature_k": len(thermal.get(key_of(temperature)) or ())}
    tvalues = _fill(tvars, tdims)
    tvalues["mode"][:] = [int(m["index_1based"]) for m in modes]
    copy_stated(thermal, tvars[1:], (), tvalues)
    write_group(g.createGroup("thermal"), tdims, tvars, tvalues,
                title="each mode's spread and mean quanta at the "
                      "modes' own temperatures")


#: WHAT A PROBED MODE'S PROBE STATES -- every variable of its group but the
#: axes, each at the probe's key, a failed node's rows ``null``, their fills
#: (`ncdata.copy_stated`).
_PROBE_STATED = tuple(v for v in _es_vars() if v.kind != "coordinate")


def _write_probe(g, modes: Sequence[Mapping]) -> None:
    """``/modes/electronic_structure`` -- one row per probed mode, at its
    nodes (§ 6.11, part 4): one window and one node count per result."""
    probed = [m for m in modes
              if m.get("electronic_structure") is not None]
    # ONE WINDOW, its size the equilibrium's, and ONE NODE COUNT.
    by = {v.name: v for v in _PROBE_STATED}
    windows = {len(stated(m["electronic_structure"],
                          by["mo_energy_eh"])[0]) for m in probed}
    counts = {len(stated(m["electronic_structure"], by["total_energy_eh"]))
              for m in probed}
    for what, sizes in (("orbital windows", windows),
                        ("node counts", counts)):
        if len(sizes) > 1:
            raise SpectraDataError(
                f"the probed modes' {what} differ ({sorted(sizes)}): "
                f"one per result")
    window = windows.pop() if windows else 0
    nodes = counts.pop() if counts else 0
    ge = g.createGroup("electronic_structure")
    vars_ = _es_vars()
    edims = {"probed_mode": len(probed), "node": nodes, "window": window}
    values = _fill(vars_, edims)
    values["node"][:] = np.arange(nodes)
    values["window"][:] = np.arange(window)
    for k, m in enumerate(probed):
        es = m["electronic_structure"]
        _refuse_unstated(es, "electronic_structure",
                         f"mode {m['index_1based']}'s electronic "
                         f"structure")
        values["probed_mode"][k] = int(m["index_1based"])
        copy_stated(es, _PROBE_STATED, (k,), values)
    write_group(ge, edims, vars_, values,
                title="the electronic-structure probe: per probed mode, "
                      "the SCF energy and an orbital window at each node "
                      "of its state, each orbital's average over the "
                      "state, its shift and its mark")


def _write_thermo(ds, thermo: Dict[str, Any]) -> None:
    """``/thermo`` and its grid -- an axis of no temperature where the
    result draws no curves; ``curves`` names the ones it holds."""
    grid = dict(thermo.pop("grid", None) or {})
    g = ds.createGroup("thermo")
    g.setncatts(_block_attrs(thermo, _THERMO, "", "the thermo block"))
    numbers, values = _block_numbers(thermo, _THERMO)
    write_group(g, {}, numbers, values,
                title="the harmonic thermochemistry at one temperature, "
                      "as its regime defines it")
    gg = g.createGroup("grid")
    said = unknown_keys(grid, [key_of(v) for v in _grid_vars()],
                        note=UNSTATED)
    if said:
        raise SpectraDataError(f"the thermo grid: {said}")
    vars_ = _grid_vars()
    dims = {"temperature_k": len(grid.get(key_of(_GRID_TEMPERATURE)) or ())}
    values = _fill(vars_, dims)
    copy_stated(grid, vars_, (), values)
    write_group(gg, dims, vars_, values,
                title="the thermochemistry drawn over temperature; "
                      "curves names the ones the result holds")
    if grid:
        gg.setncatts(json_attrs({"curves": [v.name for v in _GRID_CURVES
                                            if key_of(v) in grid]},
                                RECORD_ATTRS))


def _write_charges(ds, charges: Optional[Mapping[str, Any]],
                   atoms: AtomIndexMap, n_atoms: int) -> None:
    """``/partial_charges`` -- the force-constant run's, when the result
    states them (`engines/vibration.md` § 5.10 ②): each step's atom, axis
    and side, and every atom's charge at each step, one variable per
    partition."""
    if charges is None:
        return
    g = ds.createGroup("partial_charges")
    steps = list(charges["steps"])
    partitions = list(charges["charges_e"])
    numbers, held = _block_numbers(
        {k: charges[k] for k in _CHARGES}, _CHARGES)
    vars_ = numbers + _partial_charge_vars(partitions)
    dims = {"fc_step": len(steps), "atom": atoms}
    values = {**_fill(vars_, {"fc_step": len(steps), "atom": n_atoms}),
              **held}
    values["fc_step"][:] = np.arange(len(steps))
    values["atom"][:] = axis_values("atom", n_atoms)
    for i, s in enumerate(steps):
        copy_stated(s, _STEP_VARS, (i,), values)
    copy_stated(charges, _charge_vars(partitions), (), values)
    write_group(g, dims, vars_, values,
                title="the force-constant run's atomic charges at "
                      "each of its steps, one variable per "
                      "partition")
    g.setncatts(json_attrs({"partitions": partitions}, RECORD_ATTRS))


# --------------------------------------------------------------------- #
#  Read                                                                   #
# --------------------------------------------------------------------- #

def read_spectra_data(path, *, data=None) -> Dict[str, Any]:
    """``<label>.spectra.nc`` back as the payload the JSON holds, read by
    key -- the file's door (`runfiles.WRITTEN`): the file by its family
    (:data:`FAMILY`: another schema refused by name, one below the floor
    with its way on), the payload by the result's
    (`spectra.results.FAMILY`), so what it hands on is read, each row said
    (`execution/job-contracts.md` § 6.1b)."""
    out: Dict[str, Any] = {}
    with checked(path, family=FAMILY, error=SpectraDataUnreadable,
                 data=data) as (ds, read):
        attrs = unjson_attrs(read["attrs"], RECORD_ATTRS)
        out["schema_version"] = int(attrs["spectra_schema_version"])
        held = read_variables(ds)
        out.update(_block_back(attrs, held, _ROOT, ""))
        relaxation = _block_back(attrs, held, _RELAXATION, "relaxation_")
        out["relaxation"] = relaxation
        # /structure, and THE ATOM INDEX MAP the file states of it
        # (§ 2.2b), back as the result's own block.
        st = read_structure_group(ds["structure"],
                                  source=f"{Path(path).name}/structure")
        structure, held_flags, masses = (st["structure"], st["held"],
                                         st["masses"])
        if structure is not None:
            out["structure"] = structure
        else:
            out["frozen_atom_idxs"] = [int(i) for i, h in enumerate(held_flags)
                                       if int(h) == 1]
        out[MAP_KEY] = st["atoms"].to_dict()
        # /equilibrium
        g = ds["equilibrium"]
        qv = read_variables(g)
        eq: Dict[str, Any] = _block_back(_attrs_of(g), qv, _EQUILIBRIUM, "")
        # ITS ORBITALS, travelling whole with its energy (§ 6.2).
        energy, orbitals = (_EQUILIBRIUM_ENERGY, _equilibrium_vars()[1])
        put_at_key(eq, orbitals,
                   None if eq.get(key_of(energy)) is None
                   else [float(x) for x in qv[orbitals.name]["data"]])
        if masses is not None:
            eq["masses_amu"] = masses
        # THE POLARIZABILITY, where the run computed one: the fill where it
        # computed none.
        tensor = _polarizability_vars()[2]
        if tensor.name in qv and np.isfinite(qv[tensor.name]["data"]).all():
            put_at_key(eq, tensor, np.asarray(qv[tensor.name]["data"],
                                              dtype=float).tolist())
        out["equilibrium"] = eq
        # /modes
        g = ds["modes"]
        mv = read_variables(g)
        out["free_atom_idxs"] = [int(i) for i in mv["free_atom"]["data"]]
        n_modes = int(mv["mode"]["data"].shape[0])
        es_rows = (_probe_rows(g["electronic_structure"])
                   if "electronic_structure" in g.groups else {})
        modes = []
        for k in range(n_modes):
            idx = int(mv["mode"]["data"][k])
            # THE DERIVATION'S RULE (`spectra.derived`): an imaginary mode
            # has no zero-point amplitude and no displacement.
            amplitude = unnumber_attr(
                mv["zero_point_amplitude_amu12_ang"]["data"][k])
            m: Dict[str, Any] = {
                "index_1based": idx,
                "frequency_cm1": float(mv["frequency_cm1"]["data"][k]),
                **{key_of(MODE[name]): unnumber_attr(
                    mv[name]["data"][k])
                   for name in ("raman_activity_ang4_per_amu",
                                "ir_intensity_km_per_mol")},
                key_of(MODE["eigenvector_canonical_per_amu12"]):
                    mv["eigenvector_canonical_per_amu12"]["data"][k].tolist(),
                "eigenvector_display": mv["eigenvector_display"]["data"][k]
                .tolist(),
                "has_imag": bool(unflag(mv["has_imag"]["data"][k])),
                "electronic_structure": es_rows.get(idx),
                "ir_active": unflag(mv["ir_active"]["data"][k]),
                "raman_active": unflag(mv["raman_active"]["data"][k]),
                "activity_class": str(mv["activity_class"]["data"][k]),
                "zero_point_amplitude_amu12_ang": amplitude,
                "zero_point_displacement_ang": (
                    None if amplitude is None else
                    mv["zero_point_displacement_ang"]["data"][k].tolist()),
            }
            # THE MODE'S MECHANICS, each by its key where the file states
            # it: a payload without them has them worked out by the
            # result's rows (`spectra.results.FAMILY`).
            if "motion_share" in mv:
                m["motion_share"] = mv["motion_share"]["data"][k].tolist()
            m.update({name: unnumber_attr(mv[name]["data"][k])
                      for name in ("largest_zero_point_move_ang",
                                   "reduced_mass_amu",
                                   "force_constant_mdyn_per_ang")
                      if name in mv})
            # THE DIPOLE CHANGE: the fill value says the engine kept none.
            v = np.asarray(mv["dipole_derivative_d_per_ang_amu12"]["data"][k],
                           dtype=float)
            m["dipole_derivative_d_per_ang_amu12"] = (
                None if not np.all(np.isfinite(v)) else v.tolist())
            # THE POLARIZABILITY CHANGE, the same way, where the file
            # states it -- measured: one it does not is said missing
            # (`spectra.results.FAMILY`'s keys added).
            if "polarizability_derivative_ang2_per_amu12" in mv:
                t = np.asarray(mv["polarizability_derivative_ang2_per_amu12"]
                               ["data"][k], dtype=float)
                m["polarizability_derivative_ang2_per_amu12"] = (
                    None if not np.all(np.isfinite(t)) else t.tolist())
            modes.append(m)
        out["modes"] = modes
        # THE MODES OF ONE FREQUENCY, where the file states them: a payload
        # without them has them worked out by the result's rows.
        if "degenerate_sets" in g.groups:
            out["degenerate_sets"] = _sets_back(g["degenerate_sets"])
        # /modes/thermal: null with no mode on it, before the modes exist
        # (§ 6.5).
        if not n_modes:
            out[THERMAL_KEY] = None
        elif "thermal" in g.groups:
            tvars = _thermal_vars()
            _, temperature, spread, quanta = tvars
            tv = read_variables(g["thermal"])
            # AN IMAGINARY MODE'S ROW IS NONE, by the one rule of its
            # frequency's sign.
            rows = {v.name: [None if is_imaginary(modes[k]["frequency_cm1"])
                             else
                             np.asarray(tv[v.name]["data"][k],
                                        dtype=float).tolist()
                             for k in range(n_modes)]
                    for v in (spread, quanta)}
            out[THERMAL_KEY] = {
                key_of(temperature): [float(x) for x in
                                      tv[temperature.name]["data"]],
                key_of(spread): rows[spread.name],
                key_of(quanta): rows[quanta.name]}
        # THE FORCE CONSTANTS -- the fill before the modes exist null, as
        # the JSON states it -- where the file states them: measured, one it
        # does not is said missing by the result's keys added.
        if FORCE_CONSTANTS_KEY in mv:
            block = np.asarray(mv[FORCE_CONSTANTS_KEY]["data"], dtype=float)
            put_at_key(out, MODE[FORCE_CONSTANTS_KEY],
                       block.tolist() if np.isfinite(block).all() else None)
        out["removed_motions"] = {}
        if "removed_motions_count" in attrs:
            out["removed_motions"]["count"] = int(
                attrs["removed_motions_count"])
            put_at_key(out, MODE["removed_motion"],
                       mv["removed_motion"]["data"].tolist())
        # /thermo
        g = ds["thermo"]
        thermo = _block_back(_attrs_of(g), read_variables(g), _THERMO, "")
        gg = g["grid"]
        grid_attrs = _attrs_of(gg)
        if "curves" in grid_attrs:
            gv = read_variables(gg)
            grid = {key_of(_GRID_TEMPERATURE): [
                float(t) for t in gv[_GRID_TEMPERATURE.name]["data"]]}
            # THE CURVES THE FILE NAMES.
            named = set(grid_attrs["curves"])
            for v in _GRID_CURVES:
                if v.name in named:
                    grid[key_of(v)] = [float(x) for x in gv[v.name]["data"]]
            thermo["grid"] = grid
        out["thermo"] = thermo
        # /partial_charges, where the result states them.
        out["partial_charges"] = None
        if "partial_charges" in ds.groups:
            g = ds["partial_charges"]
            pv = read_variables(g)
            charge_attrs = _attrs_of(g)
            # EACH STEP BY ITS OWN KEYS (:data:`_STEP_VARS`): the atom, -1
            # none; the axis, empty none; the side as written.
            atom, axis, side = _STEP_VARS
            steps = []
            for i in range(int(pv["fc_step"]["data"].shape[0])):
                displaced = int(pv[atom.name]["data"][i])
                steps.append({
                    key_of(atom): None if displaced < 0 else displaced,
                    key_of(axis): str(pv[axis.name]["data"][i]) or None,
                    key_of(side): int(pv[side.name]["data"][i])})
            charges = {**_block_back(charge_attrs, pv, _CHARGES, ""),
                       "steps": steps}
            for v in _charge_vars(charge_attrs["partitions"]):
                put_at_key(charges, v, pv[v.name]["data"].tolist())
            out["partial_charges"] = charges
    # THE PAYLOAD READ BY KEY, by the result's family (`spectra.results.
    # FAMILY`): its rows applied and said, as the JSON's door reads its own
    # -- its version said once, the data file's own (`ncdata.checked`): the
    # payload is the file's mirror of it.
    out, _written = by_key(out, RESULT_FAMILY,
                           label=f"{file_label(path)}'s result",
                           error=SpectraDataUnreadable, copy=False,
                           version_said=False)
    return out


def _failed_nodes(held, k) -> List[bool]:
    """Which nodes of probed mode ``k`` failed -- their SCF energy the
    fill (``total_energy_eh``)."""
    return [unnumber_attr(x) is None
            for x in held["total_energy_eh"]["data"][k]]


def _values(read):
    """A per-node or per-mode list read back value by value."""
    return lambda held, name, k: [read(x) for x in held[name]["data"][k]]


def _by_node(read):
    """A per-node row read back, null where the node failed."""
    return lambda held, name, k: [
        None if failed else [read(x) for x in row]
        for failed, row in zip(_failed_nodes(held, k), held[name]["data"][k])]


#: EACH VARIABLE OF THE PROBE'S TABLE READ BACK (:data:`_PROBE_STATED`, the
#: writer's table the other way) -- its value at a probed mode, by its name.
_PROBE_READ = {
    "state": lambda held, name, k: held[name]["data"][k],
    "q_amu12_ang": _values(float), "weights": _values(float),
    "total_energy_eh": _values(unnumber_attr),
    "mo_energy_eh": _by_node(unnumber_attr),
    "orbital_match": _by_node(lambda x: None if int(x) < 0 else int(x)),
    "homo_index_in_window": lambda held, name, k: int(held[name]["data"][k]),
    "average_eh": _values(unnumber_attr), "shift_eh": _values(unnumber_attr),
    "marks": _values(lambda x: str(x) or None),
    "scf_conv_tol_eh": lambda held, name, k: float(held[name]["data"][k]),
    "scf_conv_tol_grad_eh":
        lambda held, name, k: float(held[name]["data"][k]),
}


def _probe_rows(group) -> Dict[int, Dict[str, Any]]:
    """``/modes/electronic_structure`` back as each probed mode's block, by
    its mode's index -- read by key: each variable the group holds by its
    name, one of the writer's table (:data:`_PROBE_STATED`) at its record
    key as :data:`_PROBE_READ` reads it, a node whose SCF energy is the
    fill a failed node, its rows null; any other under its own name, as
    the group holds it -- a probe an older molbuilder measured another way,
    for the result's row of it (`spectra.results.FAMILY`) to say and not
    read."""
    ev = read_variables(group)
    probed = [int(i) for i in ev["probed_mode"]["data"]]
    table = {var.name: var for var in _PROBE_STATED}
    held = {name: h for name, h in ev.items()
            if h["dims"][:1] == ("probed_mode",) and name != "probed_mode"}
    return {idx: {(key_of(table[name]) if name in table else name):
                  (_PROBE_READ[name](held, name, k) if name in table
                   else np.asarray(held[name]["data"][k]).tolist())
                  for name in held}
            for k, idx in enumerate(probed)}


def json_sha256_of(path) -> str:
    """THE SHA256 OF THE RESULT JSON the data file at ``path`` was written
    with -- its root's ``json_sha256``, which ties the two
    (:func:`write_spectra_data`): the result's identity whichever of its two
    files a person reads (`engines/vibration-frames.md` § 1)."""
    with checked(path, family=FAMILY,
                 error=SpectraDataUnreadable) as (_ds, read):
        return str(read["attrs"]["json_sha256"])


__all__ = ["DATA_SCHEMA", "FAMILY", "FORCE_CONSTANT_VARS",
           "POLARIZABILITY_VARS", "GRID_VARS", "MODE",
           "MODE_VARS", "RECORD_ATTRS",
           "SpectraDataError", "UNSTATED",
           "json_sha256_of", "write_spectra_data", "read_spectra_data"]


#: The modes' variables by name -- what the writer and the reader ask a
#: variable's record key of (`ncdata.key_of`).
MODE_VARS = _mode_vars()
#: THE FORCE CONSTANTS' VARIABLES, written in ``/modes`` beside its own:
#: the one table the writer writes them by.
FORCE_CONSTANT_VARS = _force_constant_vars()
#: THE STATIC POLARIZABILITY'S AXES AND VARIABLE, written in
#: ``/equilibrium``: the one table the writer writes them by.
POLARIZABILITY_VARS = _polarizability_vars()
MODE = {v.name: v for v in (*MODE_VARS, *FORCE_CONSTANT_VARS)}

#: The modes' and the thermochemistry grid's variables -- the tables
#: `data/chart_table.toml` points at, as every data file's.
GRID_VARS = _grid_vars()


#: WHAT THIS FILE STATES OF EACH BLOCK OF THE RESULT, by the result's keys:
#: the root's attributes and numbers and the blocks it gives a group or
#: an attribute of their own; the equilibrium's, its orbital energies and
#: the masses its structure group holds; a mode's variables along ``mode``
#: and its probe's subgroup; the probe's numbers and windows.
STATED_KEYS = {
    "result": frozenset({
        *_ROOT, "schema_version", "free_atom_idxs", "frozen_atom_idxs",
        "structure", "equilibrium", "modes", "relaxation", "thermo",
        "removed_motions", MAP_KEY, "partial_charges", THERMAL_KEY,
        FORCE_CONSTANTS_KEY, "degenerate_sets"}),
    "equilibrium": frozenset({*_EQUILIBRIUM, "mo_energies_eh",
                              "masses_amu", "polarizability_ang3"}),
    "mode": frozenset({
        "index_1based", "electronic_structure",
        *(key_of(v) for v in MODE_VARS
          if v.dims[:1] == ("mode",) and v.kind != "coordinate")}),
    "electronic_structure": frozenset(
        key_of(v) for v in _es_vars()
        if v.kind != "coordinate"),
}


def _refuse_unstated(block: Mapping[str, Any], name: str, where: str) -> None:
    """Refuse a key of ``block`` this file does not state -- a fact the
    writer thinks it saved and the ``.nc`` would drop."""
    said = unknown_keys(block, STATED_KEYS[name], note=UNSTATED)
    if said:
        raise SpectraDataError(f"{where}: {said}")


def _builders_blocks() -> Dict[str, Tuple[frozenset, frozenset]]:
    """WHAT EACH BLOCK'S BUILDER WRITES, against what this file's table of it
    states -- ``{block: (the builder's keys, the table's keys)}``: the
    relaxation's (`results.relaxation_block`), the thermochemistry's but its
    grid (`normal_modes.thermo_block`, through the vibrational-only block
    every route can write), the grid's (`normal_modes.THERMO_GRID_KEYS`, its
    one assembly's), a mode's thermal row's (`vibration.THERMAL_ROW_KEYS`,
    `derived.thermal_block`'s) and a degenerate set's row
    (`normal_modes.DEGENERATE_SET_KEYS`, `degenerate_set_rows`' list), each
    asked of its builder."""
    thermo = vibrational_only_thermo([], [], 300.0, n_rigid=0, why="")
    return {
        "relaxation": (
            frozenset(relaxation_block(enabled=False, already_relaxed=False)),
            frozenset(_RELAXATION)),
        "thermo": (frozenset(thermo) - {"grid"}, frozenset(_THERMO)),
        "thermo grid": (frozenset(THERMO_GRID_KEYS),
                        frozenset(key_of(v) for v in _grid_vars())),
        THERMAL_KEY: (frozenset(THERMAL_ROW_KEYS),
                      frozenset(key_of(v) for v in _thermal_vars()[1:])),
        "degenerate_sets": (frozenset(DEGENERATE_SET_KEYS),
                            frozenset(key_of(v) for v in _set_vars()[2:])),
    }


def _check_tables(written: Mapping[str, Any]) -> None:
    """Refuse a block whose keys this file states otherwise than the result
    writes them -- the blocks the reader reads key by key, by the result's
    one table of keys (`spectra.result_keys.WRITTEN_KEYS`), and the blocks
    their builders write whole (:func:`_builders_blocks`) -- at import, so
    the gap stops the first thing that loads this module, not the first run
    that fills the key: a key the result writes and this file has no row for
    would be refused at that run's write, and a row for a key no writer
    writes is a row of nothing."""
    tables = {name: (frozenset(keys), STATED_KEYS[name])
              for name, keys in written.items()}
    for name, (keys, stated_keys) in {**tables, **_builders_blocks()}.items():
        missing = sorted(keys - stated_keys)
        extra = sorted(stated_keys - keys)
        if missing or extra:
            raise SpectraDataError(
                f"spectra.datafile states the result's {name} block "
                f"otherwise than the result writes it: "
                + "; ".join(
                    [f"no row for {missing}" if missing else "",
                     f"a row for keys it does not write, {extra}"
                     if extra else ""]).strip("; ")
                + " -- give each key a row here, or drop it")


_check_tables(WRITTEN_KEYS)


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.atom_permutation",
                "molbuilder.ncdata",
                "molbuilder.persist",
                "molbuilder.spectra.derived",
                "molbuilder.spectra.normal_modes",
                "molbuilder.spectra.result_keys",
                "molbuilder.spectra.results",
                "molbuilder.vibration")


#: ITS NAME BESIDE A JOB (`runwrap.bundle_members`) -- its own, apart from the transport data file's.
TRAVELS_AS = "spectra_datafile"
