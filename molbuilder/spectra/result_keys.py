"""THE VIBRATION RESULT'S KEYS, each block's -- the rows of
`engines/vibration.md` § 6.2-6.4, and nothing else.

MODULE  spectra.result_keys (L2; it imports five words -- the atom index
        map's key, the derived mode keys, the probe's and the way on from a
        refused result (`vibration`'s), and the modes' thermal block's key
        -- and nothing else, two ways, for it travels beside the job in both
        bundles, `runwrap.members`)
ROLE    the keys of each block the reader reads key by key
        (:data:`RESULT_KEYS`, :data:`EQUILIBRIUM_KEYS`, :data:`MODE_KEYS`,
        :data:`ES_KEYS`, :data:`PARTIAL_CHARGES_KEYS`,
        :data:`CHARGE_STEP_KEYS`, :data:`OPTICAL_KEYS`, the optical
        citation's Raman step's :data:`OPTICAL_STEP_KEYS`,
        :data:`OPTICAL_MODE_KEYS`), the four the data file lays out key
        by key (:data:`WRITTEN_KEYS`) and those of them a writer states only
        where known (:data:`STATED_WHERE_KNOWN`); the words a refused result
        names --
        why an old probe is not read (:data:`OLD_PROBE_WORDS`) and the way
        on (:data:`REFUSED_WAY`).  The `relaxation`, `thermo` and
        `modes_thermal` blocks are their builders' (`results.relaxation_block`,
        `normal_modes.thermo_block` and `thermo_grid`, `derived.thermal_block`
        by `vibration.THERMAL_ROW_KEYS`), which the data file's tables state
        and check, as it loads, against what each builder writes
USED-BY the result's reader (`spectra.results`), which refuses a key
        outside them BY NAME; the data file (`spectra.datafile`), which
        states each key a writer states and checks so as it loads; the check
        of a result's modes against its force constants
        (`derived.modes_disagreements`) and the PySCF deck's line that writes
        them (`pyscf.vibration_emitters`), which ask
        :data:`FORCE_CONSTANTS_KEY`; the optical calls' data file
        (`spectra.optical_data`), which names :data:`REFUSED_WAY`

A format of ours keeps its words in one module (`model/parse.md` § 4a): a key
that starts being written is a row in § 6.2-6.4 first, then here -- and then a
row of the data file, which refuses to load without one.  Its imports are
the five words above and nothing of the reader (`results`, which loads the
parse package for the SIESTA grammar); `derived`, whose keys it imports as
it loads, asks :data:`FORCE_CONSTANTS_KEY` here inside its check, not as it
loads.
"""

from __future__ import annotations

# TWO WAYS, because this module travels beside the job in both bundles.
try:                                        # inside molbuilder
    from ..atom_permutation import MAP_KEY
    from ..vibration import PROBE_DERIVED_KEYS, RUN_THE_VIBRATION_AGAIN
    from .derived import DERIVED_MODE_KEYS, THERMAL_KEY
except ImportError:                         # beside a job, in a bundle
    from atom_permutation import MAP_KEY  # type: ignore[no-redef]
    from vibration import (  # type: ignore[no-redef]
        PROBE_DERIVED_KEYS, RUN_THE_VIBRATION_AGAIN)
    from derived import (  # type: ignore[no-redef]
        DERIVED_MODE_KEYS, THERMAL_KEY)


#: The probe's block (`engines/vibration.md` § 6.11, part 4): what the deck
#: records at the nodes, and its derived values beside them.
ES_KEYS = frozenset({
    "state", "mo_energies_eh", "scf_energies_eh", "orbital_match",
    "homo_index_in_window", "scf_conv_tol", "scf_conv_tol_grad",
    # DERIVED (`spectra.derived`) -- stated by the writer, checked on read.
    *PROBE_DERIVED_KEYS,
})
MODE_KEYS = frozenset({
    "index_1based", "frequency_cm1", "raman_activity_a4_amu",
    "ir_intensity_km_mol", "eigenvector_canonical", "eigenvector_display",
    "electronic_structure", "dipole_derivative_d_per_ang_amu12",
    # DERIVED (`spectra.derived`, `engines/vibration.md` § 6.3, § 6.6) --
    # stated by every writer, checked on read; whether the mode is imaginary
    # among them, its frequency's sign.
    *DERIVED_MODE_KEYS,
})
EQUILIBRIUM_KEYS = frozenset({
    "scf_energy_eh", "mo_energies_eh", "homo_idx", "masses_amu",
    # PySCF's static polarizability at the run's geometry, where its Raman
    # ran (`engines/vibration.md` § 4.6, § 6.2).
    "polarizability_ang3",
})
#: THE FORCE CONSTANTS' KEY (`engines/vibration.md` § 6.2): the free
#: atoms' block the modes are diagonalised from, every writer stating it
#: from the run's first write, ``null`` before the modes -- the reader's
#: check of the modes against them (`derived.modes_disagreements`, § 6.6),
#: the reader (`spectra.results`), the data file's variable
#: (`spectra.datafile`) and the PySCF deck's line ask it here.
FORCE_CONSTANTS_KEY = "hessian_eh_per_bohr2"

RESULT_KEYS = frozenset({
    "schema_version", "engine", "engine_version", "molbuilder_version",
    "timestamp", "n_atoms_total", "free_atom_idxs",
    "frozen_atom_idxs", "structure", "equilibrium", "modes",
    "selected_mode_idxs_1based",
    "config", "methods_text", "bibliography_keys", "phase_frequencies",
    "phase_relaxation", "relaxation", "thermo", "removed_motions",
    "hessian_scope", "n_atoms_in_hessian", "hessian_density_fit", "ir_route",
    "ir_fd_step_ang", "raman_route", "raman_fd_step_ang", "phase_raman",
    "phase_ir", "phase_es", "engine_metadata", "runtime_info",
    MAP_KEY, "partial_charges", "optical",
    # THE FORCE CONSTANTS the modes are diagonalised from, the free atoms'
    # block -- the modes checked against them on read (§ 6.6).
    FORCE_CONSTANTS_KEY,
    # DERIVED: each mode's spread and mean quanta at the modes' own
    # temperatures (`engines/vibration.md` § 6.2).
    THERMAL_KEY,
})
#: The force-constant run's charges (`engines/vibration.md` § 6.2)...
PARTIAL_CHARGES_KEYS = frozenset({"displacement_ang", "steps", "charges_e"})
#: ...and each of its steps'.
CHARGE_STEP_KEYS = frozenset({"atom", "axis", "side"})
#: The optical citation's keys (`engines/vibration.md` § 6.2).
OPTICAL_KEYS = frozenset({"data_file", "data_sha256", "direction",
                          "displacement_ang", "step", "selection",
                          "reference", "modes"})
#: ...its Raman step's: the rule each mode's δQ was taken by, and the
#: share of the zero-point amplitude under the second (`vibration.RAMAN_STEPS`).
OPTICAL_STEP_KEYS = frozenset({"rule", "zero_point_fraction"})
#: ...and each of its mode rows'.
OPTICAL_MODE_KEYS = frozenset({"mode", "frequency_cm1", "dq_amu12_ang",
                               "plus", "minus"})

#: WHY A SCHEMA-15 RESULT HOLDING A PROBE, AND ITS DATA FILE AT ``@11``, ARE
#: NOT READ (`engines/vibration.md` § 6.1, § 6.10, part 5): the refusal's
#: words, the JSON's reader's and the data file's.
OLD_PROBE_WORDS = ("its orbital check pushed each mode a fixed length; this "
                   "molbuilder's checks at the nodes of each mode's state")

#: THE WAY ON a refused result's words name -- the reader's
#: (`spectra.results.readable_version`, `translated`), its data file's and
#: the optical calls' file's (`persist.check_schema`): the vibration's one
#: wording of it (`vibration.RUN_THE_VIBRATION_AGAIN`), which a result
#: written before its force constants were kept names too.
REFUSED_WAY = RUN_THE_VIBRATION_AGAIN

#: WHAT A WRITER STATES OF EACH BLOCK -- every key the reader takes.  The
#: data file states each, and checks so as it loads (`spectra.datafile`), so
#: a key a writer starts stating is a row there too, never dropped from the
#: ``.nc``.
WRITTEN_KEYS = {
    "result": RESULT_KEYS,
    "equilibrium": EQUILIBRIUM_KEYS,
    "mode": MODE_KEYS,
    "electronic_structure": ES_KEYS,
}

#: THE KEYS A WRITER STATES ONLY WHERE THEY ARE KNOWN, each block's
#: (`engines/vibration.md` § 6.2, § 6.10, part 2): the held atoms, as the
#: structure's label or, before any geometry exists, as their own list --
#: one of the two, which the reader asks for itself; the equilibrium's
#: masses, stated with the geometry, and its polarizability, where PySCF's
#: Raman ran.  Every other key of :data:`WRITTEN_KEYS` is stated from the
#: run's first write, and the reader refuses a block missing one by the
#: block's name and the key's (`results.SpectraResults.from_dict`).
STATED_WHERE_KNOWN = {
    "result": frozenset({"structure", "frozen_atom_idxs"}),
    "equilibrium": frozenset({"masses_amu", "polarizability_ang3"}),
}


__all__ = ["ES_KEYS", "MODE_KEYS", "EQUILIBRIUM_KEYS", "RESULT_KEYS",
           "FORCE_CONSTANTS_KEY",
           "PARTIAL_CHARGES_KEYS", "CHARGE_STEP_KEYS", "OPTICAL_KEYS",
           "OPTICAL_STEP_KEYS",
           "OPTICAL_MODE_KEYS", "WRITTEN_KEYS", "STATED_WHERE_KNOWN",
           "OLD_PROBE_WORDS", "REFUSED_WAY"]


#: WHAT THIS MODULE NEEDS BESIDE IT in a job's bundle -- the modules it
#: imports there by their bare names (`runwrap.bundle_members`).
TRAVELS_WITH = ("molbuilder.atom_permutation",
                "molbuilder.spectra.derived", "molbuilder.vibration")
