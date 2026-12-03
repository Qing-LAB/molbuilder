"""What a vibration's result is, asked of results real runs wrote
(`engines/vibration.md` § 6; `process/testing.md` § 6).

A result is what a run derives, so a test of what its reader, its data file or
the load door make of one reads a result a run wrote, here, in this pass
(`support.real_runs`): every state a real run's file passes through, each a row
of :data:`_PYSCF` or :data:`_SIESTA` -- a run's own file once it ended, and,
while it went, the version of it kept as the run wrote it
(`RealRun.versions`).

The reader's refusals of a file edited by hand are asked of two rules
alone (`process/testing.md` § 3b, § 6): a file of another version -- the
result, its data file and the optical calls' file -- what the writer wrote
with its version set
(:func:`test_a_file_of_another_version_is_refused_by_that_version`); and a
probed mode's stored average its own node energies contradict, the run's
file edited at one number, since no writer states one
(:func:`test_a_stored_probe_average_its_node_energies_contradict_is_refused`).
What the rest of `engines/vibration.md` § 6.7 refuses is asked from the
other side: what the writers write is what those rules call correct.  WHAT
NO RUN WRITES GOES UNSEEN HERE: those refusals themselves; modes with no
geometry, which the load door would serve without their shares.

What the runs' science says -- frequencies, intensities against their windows,
the bends' degeneracy, the thermochemistry -- is `test_vibration_e2e.py`'s and
`test_siesta_vibration_e2e.py`'s, on these same runs.

Beside them, the Results tab's spectra page on those runs, in a browser
(`support.spectra_page`): each chart's export, the animation's column, the
remembered settings across a reload and the line under the animation.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from unittest.mock import ANY

import numpy as np
import pytest

from molbuilder.postprocess import states as chains
from molbuilder.runfiles import (ROLE_OPTICAL, ROLE_SPECTRA,
                                 ROLE_SPECTRA_DATA, compose, stem_before)
from molbuilder.runs import on_label_at
from molbuilder.sidecars.spectra import (SpectraJsonSchemaError,
                                         dump_spectra_json, parse_spectra_json,
                                         write_spectra_payload)
from molbuilder.spectra.datafile import read_spectra_data
from molbuilder.spectra.results import SCHEMA_VERSION
from molbuilder.structure import Structure
from support.pages import spectra_served


def _read(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _final(run):
    """The result the run's own folder holds now it ended, by the one door
    for a result on the label."""
    return on_label_at(run.attempt("freq"), ROLE_SPECTRA)


def _data_file(result):
    """The data file beside ``result``, by the name the catalogue gives it."""
    return result.with_name(compose(stem_before(result.name, ROLE_SPECTRA),
                                    ROLE_SPECTRA_DATA))


def _column(modes, key):
    """A strength's column, as `engines/vibration.md` § 6.5 tells them apart:
    ``null`` on every mode, or a number on every mode; ``None`` with no mode
    yet.  A column mixing the two is neither, and fails its row."""
    if not modes:
        return None
    stated = {m[key] is None for m in modes}
    return {frozenset({True}): "null",
            frozenset({False}): "numbers"}.get(frozenset(stated), "mixed")


def _held(d) -> list:
    """The held atoms where the file states them: its structure's label, or,
    before any geometry exists, a list of their own (§ 6.10, part 2)."""
    if "structure" in d:
        assert "frozen_atom_idxs" not in d, "the held atoms stated twice"
        return Structure.from_dict(d["structure"]).frozen_atoms or []
    return d["frozen_atom_idxs"]


def _facts(d) -> dict:
    """What a result states of its state, in the terms of
    `engines/vibration.md` § 4.9, § 6.2 and § 6.5."""
    eq, modes = d["equilibrium"], d["modes"]
    energies = {eq[k] is None
                for k in ("scf_energy_eh", "mo_energies_eh", "homo_idx")}
    assert len(energies) == 1, "the energy subgroup travels whole or not at all"
    return {
        "phases": {p: d[f"phase_{p}"]
                   for p in ("relaxation", "frequencies", "raman", "ir", "es")},
        "geometry": "structure" in d,
        "held": _held(d),
        "energies": not energies.pop(),
        "masses": "masses_amu" in eq,
        # PySCF's static polarizability at its geometry, where its Raman ran
        # (§ 4.6, § 6.2: v18).
        "polarizability": eq.get("polarizability_ang3") is not None,
        "modes": len(modes),
        "infrared": _column(modes, "ir_intensity_km_mol"),
        "raman": _column(modes, "raman_activity_a4_amu"),
        "probed": [m["index_1based"] for m in modes
                   if m["electronic_structure"] is not None],
        "thermo": d["thermo"].get("regime"),
        "removed": d["removed_motions"].get("count"),
        "routes": (d["ir_route"], d["raman_route"]),
        "charges": d["partial_charges"] is not None,
        "optical": d["optical"] is not None,
    }


def _phases(relaxation, frequencies, raman, ir, es) -> dict:
    return {"relaxation": relaxation, "frequencies": frequencies,
            "raman": raman, "ir": ir, "es": es}


_DONE, _RUNNING, _EMPTY, _NOT = "complete", "running", "empty", "not requested"

#: A file before its geometry, as § 6.5 says it reads from its first write:
#: `null` where a phase has given no value yet, `none` for a route, empty for
#: the blocks.
_FIRST = {"geometry": False, "energies": False, "masses": False,
          "polarizability": False, "modes": 0,
          "infrared": None, "raman": None, "probed": [], "thermo": None,
          "removed": None, "routes": ("none", "none"), "charges": False,
          "optical": False}
#: A PySCF file at its end but for what its row says: the geometry, its
#: energies and masses, a free molecule's modes and thermochemistry.
_PYSCF_END = {"geometry": True, "energies": True, "masses": True,
              "polarizability": False, "held": [],
              "modes": 3, "infrared": "null", "raman": "null", "probed": [],
              "thermo": "rrho", "removed": 6, "routes": ("none", "none"),
              "charges": False, "optical": False}
#: The SIESTA run's file, once its force constants are recorded (§ 6.5): no
#: energy subgroup, no strength on any mode, its carbon held -- two turns about
#: it removed -- its charges and its optical citation stated.
_SIESTA_END = {"geometry": True, "energies": False, "masses": True,
               "polarizability": False, "held": [2],
               "modes": 4, "infrared": "null", "raman": "null", "probed": [],
               "thermo": "vibrational-only", "removed": 2,
               "routes": ("charges", "optical"), "charges": True,
               "optical": True}


#: EVERY STATE A PYSCF RUN'S FILE PASSES THROUGH, a row each: the run, the
#: version of its file, and what it states there.
_PYSCF = {
    "no geometry yet": (
        "held", lambda d: d["phase_relaxation"] == _RUNNING,
        {**_FIRST, "held": [0],
         "phases": _phases(_RUNNING, _EMPTY, _NOT, _EMPTY, _NOT)}),
    "a geometry and no modes yet": (
        "held", lambda d: d["phase_frequencies"] == _RUNNING,
        {**_PYSCF_END, "held": [0], "modes": 0, "infrared": None, "raman": None,
         "thermo": None, "removed": None,
         "phases": _phases(_DONE, _RUNNING, _NOT, _EMPTY, _NOT)}),
    "modes, and its infrared running": (
        "held", lambda d: d["phase_ir"] == _RUNNING,
        {**_PYSCF_END, "held": [0], "thermo": "vibrational-only", "removed": 3,
         "routes": ("finite-difference", "none"),
         "phases": _phases(_DONE, _DONE, _NOT, _RUNNING, _NOT)}),
    "ended, atoms held": (
        "held", None,
        {**_PYSCF_END, "held": [0], "infrared": "numbers",
         "thermo": "vibrational-only", "removed": 3,
         "routes": ("finite-difference", "none"),
         "phases": _phases(_DONE, _DONE, _NOT, _DONE, _NOT)}),
    "ended, Raman asked and no infrared": (
        "water", None,
        {**_PYSCF_END, "raman": "numbers", "polarizability": True,
         "routes": ("none", "finite-difference"),
         "phases": _phases(_DONE, _DONE, _DONE, _NOT, _NOT)}),
    "ended, infrared and the probe": (
        # WHICH ROUTE gave its infrared is the env's to say: test_vibration_e2e.
        "probed", None,
        {**_PYSCF_END, "infrared": "numbers", "probed": [1, 3],
         "routes": (ANY, "none"),
         "phases": _phases(_DONE, _DONE, _NOT, _DONE, _DONE)}),
    "ended, two modes imaginary": (
        "linear", None,
        {**_PYSCF_END, "modes": 4, "removed": 5,
         "phases": _phases(_NOT, _DONE, _NOT, _NOT, _NOT)}),
}

#: ...AND A SIESTA RUN'S, from the record step on (§ 5.11, part 3, § 6.2):
#: nothing is written before its force constants are.
_SIESTA = {
    "its optical calls to come": (
        lambda d: d["phase_raman"] == _RUNNING,
        {**_SIESTA_END, "phases": _phases(_DONE, _DONE, _RUNNING, _DONE, _NOT)}),
    "ended": (
        None,
        {**_SIESTA_END, "phases": _phases(_DONE, _DONE, _DONE, _DONE, _NOT)}),
}


class _EveryState:
    """What holds of a result at every state a real run's file passes through
    -- a row of a table each, ``state`` (the file, what it states there)."""

    def test_the_file_states_what_its_state_is(self, state):
        """§ 4.9, § 6.2, § 6.5: which phases are where, the held atoms in their
        one place, the energy subgroup whole or absent, `null` where a strength
        was not computed and a number where it was, the blocks and routes.
        THE SILENT FAILURE: a reader of the live file -- the poller, the
        phase dots -- told something else of a run still going, which nothing
        that reads a finished run can see."""
        path, states = state
        assert _facts(_read(path)) == states

    def test_read_and_written_again_it_is_the_same_file(self, state, tmp_path):
        """`spectra/results.py`: `from_dict(to_dict(x)) == x`, on what a run
        wrote: every key, every number bit for bit, every `null` a `null`.  It
        is what stands for each key read from its neighbour: a run's numbers
        are all different, so an orbital window at -A read as the one at +A,
        the canonical eigenvector read from the display form or a number
        rounded on read does not come back the same.  And the file is what the
        writer promises (§ 6.8) and the registry's own: no byte-order mark, its
        parser found by the one door (`model/parse.md` § 3) -- dropped from the
        registry, a result is listed with `parser: null` and the picker drops
        it, while every read here still reads it."""
        from molbuilder.parse import detect
        path, _states = state
        raw = path.read_bytes()
        assert raw[:1] == b"{", raw[:3]
        written = json.loads(raw.decode("utf-8"))
        again = tmp_path / path.name
        dump_spectra_json(parse_spectra_json(path), again)
        assert _read(again) == written
        assert detect(str(path)).name == "spectra-json"

    def test_the_reader_holds_the_geometry_and_energies_it_was_given(self, state):
        """The typed side (`spectra/results.py`), which every reader but the
        wire takes: the geometry a mode's eigenvectors belong to, under
        `equilibrium_elements`, from the file's one structure -- a displacement
        otherwise drawn on whatever structure is loaded -- and the reference
        energies as arrays, each `None` while the file states none."""
        path, _states = state
        d, got = _read(path), parse_spectra_json(path)
        if "structure" in d:
            assert "elements" not in d["equilibrium"]
            assert got.equilibrium_elements == d["structure"]["elements"]
            np.testing.assert_array_equal(got.equilibrium_positions_ang,
                                          d["structure"]["positions"])
        else:
            assert got.equilibrium_elements is None
            assert got.equilibrium_positions_ang is None
        if d["equilibrium"]["mo_energies_eh"] is None:
            assert got.equilibrium_mo_energies_eh is None
        else:
            assert isinstance(got.equilibrium_mo_energies_eh, np.ndarray)
            np.testing.assert_array_equal(got.equilibrium_mo_energies_eh,
                                          d["equilibrium"]["mo_energies_eh"])

    def test_the_atoms_it_is_about_are_the_structures(self, state):
        """§ 6.2, § 6.10, part 2: the free atoms are the complement of the held
        ones, ascending -- the order of every mode's rows -- one row each, and
        `len(modes) = 3 n_free - removed`.  THE SILENT FAILURE: the viewer
        scatters each row onto the atom the list names, so a list that does
        not partition the structure animates the wrong atoms."""
        path, _states = state
        d = _read(path)
        free = d["free_atom_idxs"]
        assert free == [i for i in range(d["n_atoms_total"])
                        if i not in _held(d)]
        for m in d["modes"]:
            assert np.shape(m["eigenvector_canonical"]) == (len(free), 3)
            assert np.shape(m["eigenvector_display"]) == (len(free), 3)
        if d["modes"]:
            assert len(d["modes"]) == 3 * len(free) - d["removed_motions"]["count"]

    def test_each_mode_states_its_two_forms_and_the_reader_never_crosses_them(
            self, state):
        """§ 6.3, the two forms: the canonical one `sum m|L|^2 = 1` in the
        file's masses, the science form; the display one the same rescaled so
        its largest absolute component is 1, the animation's -- and the reader
        hands each back under its own name.  THE SILENT FAILURE: every
        intensity and physical amplitude pairs with the canonical form, so a
        reader serving the display form there is wrong by a per-mode factor,
        with nothing on the page to say so."""
        path, _states = state
        d, got = _read(path), parse_spectra_json(path)
        if not d["modes"]:
            return
        masses = np.asarray(d["equilibrium"]["masses_amu"])[d["free_atom_idxs"]]
        for row, mode in zip(d["modes"], got.modes):
            canonical = np.asarray(row["eigenvector_canonical"])
            display = np.asarray(row["eigenvector_display"])
            assert float((masses[:, None] * canonical ** 2).sum()) == \
                pytest.approx(1.0, abs=1e-6), row["index_1based"]
            assert np.abs(display).max() == pytest.approx(1.0, abs=1e-12)
            np.testing.assert_allclose(
                display, canonical / np.abs(canonical).max(), atol=1e-12)
            np.testing.assert_array_equal(mode.eigenvector_canonical, canonical)
            np.testing.assert_array_equal(mode.eigenvector_display, display)

    def test_the_data_file_gives_back_the_payload_the_json_holds(
            self, state, tmp_path):
        """§ 6.10, part 5, *"Read back, the NetCDF gives the payload the JSON
        holds, and that round trip is the file's test"* -- the file the job
        wrote beside its result, in the job's env, and the one the writer
        writes from any version of the result -- each naming the JSON bytes it
        was written with.  THE SILENT FAILURE: a variable, attribute or
        encoding of the `.nc` that drops or bends a value -- a `null` read back
        as a number, a flag as an int, a block's key lost, the reference step's
        atom as -1 -- which reading the writer's code does not show, because
        the loss is in the pairing of the writer's table with the reader's."""
        import netCDF4
        path, _states = state
        payload = _read(path)
        written = tmp_path / path.name
        write_spectra_payload(payload, written)
        pairs = [written]
        if (path.parent / "run.json").is_file():
            pairs.append(path)
        for result in pairs:
            nc = _data_file(result)
            assert nc.is_file(), "the data file is written beside the JSON"
            assert read_spectra_data(nc) == payload, nc
            with netCDF4.Dataset(str(nc)) as ds:
                said = ds.getncattr("json_sha256")
            assert said == hashlib.sha256(result.read_bytes()).hexdigest(), nc

    def test_the_load_door_serves_it_and_adds_what_only_it_can(
            self, state, web_client, monkeypatch):
        """`web/spectra.md` § 2, § 2.1, § 6, `engines/vibration.md` § 6.6:
        `POST /api/spectra/load` answers the file's own fields unchanged -- a
        `null` a `null` -- at every state of a run, but each mode's marks and
        class, served as the page shows them: a view's mark where one is
        shown (a held result's infrared, by default), else the mode's own --
        the file's, its stored marks the default share's, none asked here --
        and the class the two make by the one rule.  It adds, never into the
        file, each mode's element shares where the file states a geometry,
        and the frame set's readout -- the motion toolkit's, on the file's
        own modes -- the mode bound to the thermal chain at the temperature
        its thermochemistry states, the state said back as the dialog holds
        it; no temperature stated, or no geometry yet, none.  THE SILENT
        FAILURE: the viewer drawing what the file does not state, a cell's
        mark and the rug's colour beside it from two different verdicts, or
        a computed field leaking into the format, which the writer would
        then write as if the schema declared it."""
        from molbuilder.postprocess import vibration
        from molbuilder.spectra.activity import marks_and_class
        from molbuilder.vibration_frames import readout
        path, states = state
        d = _read(path)
        served = spectra_served(web_client, monkeypatch, path)
        for key in d:
            if key not in ("modes", "methods_text"):
                assert served[key] == d[key], key
        kelvin = d["thermo"].get("temperature_K")
        # THE GEOMETRY AS THE ROW STATES IT (§ 6.5): read where it is stated,
        # none before.
        v = vibration(path) if states["geometry"] else None
        if kelvin is None or v is None:
            assert "frameset_state" not in served
        else:
            assert served["frameset_state"] == {"temperature_k": kelvin}
        # THE VIEW SHOWN FOR EACH MARK, where one is (`web/spectra.md` § 2.1).
        views = {"ir_active": served.get("infrared"),
                 "raman_active": served.get("raman")}
        marks = ("ir_active", "raman_active", "activity_class")
        assert len(served["modes"]) == len(d["modes"])
        for row, mode in zip(d["modes"], served["modes"]):
            own = {k: value for k, value in row.items() if k not in marks}
            assert {k: mode[k] for k in own} == own
            shown = {key: row[key] if view is None else next(
                         (m[key] for m in view["modes"]
                          if m["index_1based"] == row["index_1based"]), None)
                     for key, view in views.items()}
            assert {k: mode[k] for k in marks} == marks_and_class(**shown), \
                row["index_1based"]
            assert "motion_share_by_element" not in row
            assert "motion_share_by_element" in mode
            if kelvin is None or v is None:
                assert "frameset" not in mode
            else:
                assert mode["frameset"] == readout(
                    v.mode(mode["index_1based"]),
                    chains.thermal(temperature_k=kelvin))

    def test_its_timestamp_is_the_clock_its_runs_records_are_stamped_by(
            self, state):
        """§ 6.2: a result's `timestamp` by the clock every record of its
        run is stamped with (`runrecord.stamp`: UTC, to the second, ``Z``),
        on both engines, at every state its file passes through -- the
        PySCF script's since 2.89.0 too.  THE SILENT FAILURE: a spelling of
        its own -- microseconds, an offset -- the run's records do not
        compare with."""
        import re
        path, _states = state
        stamped = _read(path)["timestamp"]
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
                            stamped), stamped


@pytest.fixture(scope="module", params=list(_PYSCF))
def pyscf_state(request, real_water_vibration, real_water_held,
                real_water_probed, real_water_linear):
    runs = {"water": real_water_vibration, "held": real_water_held,
            "probed": real_water_probed, "linear": real_water_linear}
    which, holds, states = _PYSCF[request.param]
    run = runs[which]
    return (_final(run) if holds is None else run.version_where(holds)), states


@pytest.fixture(scope="module", params=list(_SIESTA))
def siesta_state(request, real_co2_vibration):
    holds, states = _SIESTA[request.param]
    run = real_co2_vibration
    return (_final(run) if holds is None else run.version_where(holds)), states


class TestOnPySCF(_EveryState):

    @pytest.fixture
    def state(self, pyscf_state):
        return pyscf_state


class TestOnSIESTA(_EveryState):

    @pytest.fixture
    def state(self, siesta_state):
        return siesta_state


# --------------------------------------------------------------------- #
#  The element shares -- by the masses the file states                   #
# --------------------------------------------------------------------- #


#: Each label the runs below write, as the element it is
#: (`model/chemistry.md` § 3: a species label names an element).
_ELEMENT_OF_LABEL = {"O": "O", "H": "H", "H1": "H", "H2": "H"}


@pytest.mark.parametrize("fixture_name", ["water", "held", "linear"])
def test_each_elements_share_is_its_part_of_the_mass_weighted_motion(
        fixture_name, real_water_vibration, real_water_held, real_water_linear,
        web_client, monkeypatch):
    """`web/spectra.md` § 4.2, on real modes -- free water, held water whose
    rows are not the atoms' own numbers, and water whose hydrogens carry labels
    of their own: an ELEMENT's share is `sum m|L|^2` over its atoms, and each
    row is the atom the free list names.  THE SILENT FAILURES: a row read as
    the atom of its own position -- with the oxygen held, a hydrogen's motion
    handed to the oxygen; a labelled water's owner split in two, "44% H1, 44%
    H2".  Asked by label (`engines/vibration.md` § 6.11, part 6), the script
    door gives each label its own share -- the one place the two hydrogens
    stand apart.  The trap the share exists for, a heavy atom owning a mode
    while moving less, is `spectra/test_motion_share.py`'s, on the numbers
    of the mode that showed it."""
    run = {"water": real_water_vibration, "held": real_water_held,
           "linear": real_water_linear}[fixture_name]
    path = _final(run)
    d = _read(path)
    elements = [_ELEMENT_OF_LABEL[e] for e in d["structure"]["elements"]]
    masses = d["equilibrium"]["masses_amu"]
    served = spectra_served(web_client, monkeypatch, path)
    for row, mode in zip(d["modes"], served["modes"]):
        weight = {}
        for atom, moved in zip(d["free_atom_idxs"], row["eigenvector_canonical"]):
            weight[elements[atom]] = weight.get(elements[atom], 0.0) + (
                masses[atom] * float(np.dot(moved, moved)))
        total = sum(weight.values())
        assert mode["motion_share_by_element"] == pytest.approx(
            {el: w / total for el, w in weight.items()}, abs=1e-12)
    # A LABEL'S SHARE, the script door's (§ 6.11, part 6): each label as
    # written, its atoms' m|L|^2 over the total -- the labelled hydrogens
    # apart, where their element is one.
    from molbuilder.postprocess import vibration
    labels = d["structure"]["elements"]
    for row, mode in zip(d["modes"], vibration(path).modes):
        weight = {}
        for atom, moved in zip(d["free_atom_idxs"], row["eigenvector_canonical"]):
            weight[labels[atom]] = weight.get(labels[atom], 0.0) + (
                masses[atom] * float(np.dot(moved, moved)))
        total = sum(weight.values())
        assert mode.motion_shares(by="label") == pytest.approx(
            {label: w / total for label, w in weight.items()}, abs=1e-12)


# --------------------------------------------------------------------- #
#  A file of another version -- the one refusal shown                    #
# --------------------------------------------------------------------- #


def test_a_pyscf_vibrations_export_holds_its_relaxations_steps(
        real_water_vibration, tmp_path, monkeypatch):
    """`model/datafiles.md` § 9.5: a vibration's export holds its runs'
    steps.  On PySCF one process relaxes the water and then computes its
    Hessian: its run folder opens the result, and the relaxation's steps are
    in the run's log beside it (`runs.steps_at`).  Every step ran an SCF, its
    last row's energy the step's (§ 2a rule 2, § 9.0.6).  And a share named
    for it (`engines/vibration.md` § 5.11, part 10): the Raman view's, which a
    PySCF result has none of -- refused in the export's words, naming where
    its marks at another share are asked, never sending the person to name
    a laser it would refuse next.

    THE SILENT FAILURE: the export saying the vibration's runs hold no step
    while its relaxation took several; a refusal that goes in a circle."""
    from conftest import point_the_one_door_at
    from molbuilder.postprocess import read_steps_data
    from molbuilder.task import of as task_of
    from support.road import jobset
    run = real_water_vibration
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    said = jobset("export", "--bundle", run.bundle, "--format", "netcdf",
                  "--to", tmp_path)
    assert said.exit_code == 0, said.output
    alone = jobset("export", "--bundle", run.bundle, "--format", "netcdf",
                   "--to", tmp_path / "alone", "--activity-share", 0.01)
    assert alone.exit_code != 0 and all(
        w in alone.output for w in (
            # ...the ask as the command line writes it
            # (`model/datafiles.md` § 5a).
            "--activity-share is the Raman view's, taken at a laser",
            # ...the route's own door's words (`raman.require_optical_route`).
            "Raman is not SIESTA's optical route",
            "there is no spectrum to take a laser to",
            "Active above … of the strongest",
            "engines/vibration-postprocessing.md § 3")
    ) and "name the laser" not in alone.output, alone.output
    label = task_of(run.bundle).label
    data = read_steps_data(
        tmp_path / f"{label}.vibration-netcdf" / f"{label}.steps.nc")
    runs = data["groups"]["runs"]["variables"]
    assert list(runs["run"]["data"]) == [
        run.attempt("freq").relative_to(run.bundle).as_posix()]
    steps = data["groups"]["steps"]["variables"]
    scf = data["groups"]["steps/scf"]["variables"]
    energy = steps["total_energy_ev"]["data"]
    assert len(energy) > 0
    for k, e in enumerate(energy):
        n = scf["scf_cycles"]["data"][k]
        assert n > 0, (k, n)
        np.testing.assert_allclose(
            scf["scf_energy_ev"]["data"][k, int(n) - 1], e, atol=1e-6)


def _es_rows(page) -> dict:
    """The probe panel's numbers as drawn: each row's name and its value."""
    page.locator("#es-summary dt").first.wait_for(state="visible")
    names = page.locator("#es-summary dt").all_inner_texts()
    values = page.locator("#es-summary dd.es-val").all_inner_texts()
    return dict(zip(names, values))


def test_the_probes_sentences_wrap_beside_a_readable_level_diagram(
        real_water_probed, page, monkeypatch):
    """`web/spectra.md` § 3.1: what the probe says of itself -- the bond
    check's line among it, the largest straight-line stretch of a bond
    against that bond's zero-point width -- is said under the numbers, and
    the numbers sit beside the diagram: the sentences wrap to the column the
    number rows set (the stylesheet's ``--es-numbers-min``, "set by the
    longest row"), never widening it, so the diagram keeps at least the
    width it stays readable at (``--sp-figure-min``, 22rem).  THE SILENT
    FAILURE: the bond check's line, one long sentence, widening the numbers'
    column until the level diagram beside it was 2 px wide, its plot
    spilling out of its frame and its zoom out of the window."""
    from support.spectra_page import spectrum_opened
    page.set_viewport_size({"width": 1400, "height": 900})
    with spectrum_opened(page, real_water_probed, monkeypatch.setenv):
        page.wait_for_selector("#modes-tbody tr", state="attached",
                               timeout=60000)
        page.locator('#modes-tbody tr[data-mode="1"]').click()
        page.locator('[aria-controls="mode-tab-es"]').click()
        said = page.locator("#es-summary > p.status")
        said.first.wait_for(state="visible")
        lines = said.all_inner_texts()
        diagram = page.locator("#es-bar-diagram").bounding_box()
        rem = page.evaluate("parseFloat(getComputedStyle("
                            "document.documentElement).fontSize)")
    assert any(line.startswith("the straight-line move of mode 1 stretches")
               for line in lines), lines
    assert diagram["width"] >= 22 * rem, (diagram, rem)


def test_each_vibration_chart_exports_what_it_draws(real_water_probed, page,
                                                     monkeypatch, tmp_path):
    """`web/results.md` § 1.2, `model/datafiles.md` § 9.7: the vibration's four
    charts each export what they draw, held to the run's result file: the
    spectrum -- a sealed chart, read through its one door -- each mode's IR
    band at its frequency as a percentage of the strongest, and its curve
    reaching the strongest; the probed mode's orbitals, each at the nodes
    of its state along Q, the probe's energies in eV -- and the probe's
    panel and the table's gap shift reading the numbers the load door
    serves, a marked level named by its mark (`web/spectra.md` § 3.1); the
    thermochemistry over temperature, the
    grid less E_elec in kcal/mol; its parts at the headline temperature, the
    last the free energy. Each keeps Plotly's toolbar, less its picture
    button, with its Export above the drawing.

    THE SILENT FAILURE: a sealed chart that exports nothing, a level diagram
    exporting its dashes, a thermochemistry in hartree; a chart with no zoom
    or reset, or an Export over its toolbar."""
    from molbuilder import constants as C
    from molbuilder.postprocess import read_chart_data
    from support.pages import chart_exported, export_clear_of_the_chart
    from support.spectra_page import spectrum_opened
    run = real_water_probed
    d = _read(_final(run))
    kcal = C.HARTREE_EV / C.KCAL_MOL_EV

    def curves(path, group):
        """The file read back through its reader: each curve of ``group``,
        its x and y, and its name."""
        v = read_chart_data(path)["groups"][group]["variables"]
        x = next(k for k in v if k not in (group, "curve", "curve_point",
                                           "curve_name", "curve_hidden"))
        return [(v[x]["data"][k], np.asarray(v[group]["data"][k], float),
                 str(v["curve_name"]["data"][k]))
                for k in range(len(v[group]["data"]))]

    def exported(box):
        export_clear_of_the_chart(box)
        return chart_exported(page, box, "NetCDF", tmp_path)
    with spectrum_opened(page, run, monkeypatch.setenv):
        page.wait_for_selector("#modes-tbody tr", state="attached",
                               timeout=60000)
        spec = exported(page.locator("#spectrum-chart-wrap"))
        # THE SEALED PICTURE, made inside the seal.
        png = chart_exported(page, page.locator("#spectrum-chart-wrap"),
                             "PNG", tmp_path)
        # THE TABLE'S GAP SHIFT, each probed mode's, as drawn (meV).
        gap_cells = {k: page.locator(f'#modes-tbody tr[data-mode="{k}"] '
                                     f'td.es-col').nth(4).inner_text()
                     for k in (1, 3)}
        page.locator('#modes-tbody tr[data-mode="1"]').click()
        page.locator('[aria-controls="mode-tab-es"]').click()
        levels = exported(page.locator("#es-bar-diagram"))
        panels = {1: _es_rows(page)}
        page.locator('[aria-controls="mode-tab-table"]').click()
        page.locator('#modes-tbody tr[data-mode="3"]').click()
        page.locator('[aria-controls="mode-tab-es"]').click()
        panels[3] = _es_rows(page)
        page.locator('[aria-controls="mode-tab-thermo"]').click()
        thermo = exported(page.locator("#thermo-curves"))
        parts = exported(page.locator("#thermo-decomp"))

    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", png.name
    modes = d["modes"]
    ir = np.array([m["ir_intensity_km_mol"] for m in modes], float)
    (x, y, _name), = curves(spec, "ir_intensity_relative_percent")
    np.testing.assert_allclose(x, [m["frequency_cm1"] for m in modes])
    np.testing.assert_allclose(y, ir / ir.max() * 100)
    (_x, line, _name), = curves(spec, "ir_curve_relative_percent")
    assert np.nanmax(line) >= 100 - 1e-9, np.nanmax(line)

    block = modes[0]["electronic_structure"]
    order = np.argsort(block["q_amu12_ang"])
    nodes = np.asarray(block["mo_energies_eh"]) * C.HARTREE_EV
    drawn = curves(levels, "mo_energy_ev")
    assert len(drawn) == nodes.shape[1], [c[2] for c in drawn]
    for i, (x, y, name) in enumerate(drawn):
        np.testing.assert_allclose(x, np.asarray(block["q_amu12_ang"])[order])
        np.testing.assert_allclose(y, nodes[order, i])
    assert drawn[block["homo_index_in_window"]][2] == "HOMO"
    # A MARKED ORBITAL NAMED BY ITS MARK on its line (`web/spectra.md`
    # § 3.1): exactly the orbitals the record marks -- the bend's LUMO+2 to
    # LUMO+5 `reordered` on the real water.
    assert any(block["marks"]), block["marks"]
    for (_x, _y, name), mark in zip(drawn, block["marks"]):
        assert name.endswith(f" ({mark})") == (mark is not None), (name,
                                                                    mark)

    # THE PANEL AND THE TABLE READ THE SERVED VIEW (`web/spectra.md` § 3.1):
    # each number the load door's, in meV or eV, a marked level named so.
    from molbuilder.postprocess import vibration
    v = vibration(_final(run))
    mev = lambda x: f"{x * C.HARTREE_EV * 1000:.3f}"
    for k, rows in panels.items():
        probe = v.mode(k).probe
        h = probe.homo_index_in_window
        name = "HOMO" + (f" ({probe.marks[h]})" if probe.marks[h] else "")
        assert rows[name] == f"{probe.mo_energies_eh[0][h] * C.HARTREE_EV:.4f}"
        shift = probe.shift_eh[h]
        assert rows[name.replace("HOMO", "HOMO shift")] == (
            "—" if shift is None else mev(shift)), rows
        gap = probe.gap_shift_eh
        assert gap_cells[k] == ("—" if gap is None else
                                f"{gap * C.HARTREE_EV * 1000:.2f}"), gap_cells
    assert "HOMO (noise)" in panels[3], panels[3]

    grid = d["thermo"]["grid"]
    T = np.asarray(grid["temperatures_K"], float)
    E = d["equilibrium"]["scf_energy_eh"]
    for group, want in (
            ("free_energy_above_electronic_kcal_per_mol",
             (np.asarray(grid["g_eh"]) - E) * kcal),
            ("enthalpy_above_electronic_kcal_per_mol",
             (np.asarray(grid["h_eh"]) - E) * kcal),
            ("temperature_times_entropy_kcal_per_mol",
             T * np.asarray(grid["s_eh_k"]) * kcal)):
        (x, y, _name), = curves(thermo, group)
        np.testing.assert_allclose(x, T)
        np.testing.assert_allclose(y, want)
    (labels, y, _name), = curves(parts, "part_kcal_per_mol")
    i0 = int(np.argmin(np.abs(T - d["thermo"]["temperature_K"])))
    # EACH PART BY ITS NAME, the zero-point energy first, the free energy last.
    zpe = grid["zpe_eh"][i0] * kcal
    assert str(labels[0]) == "ZPE" and y[0] == pytest.approx(zpe), (labels, y)
    assert str(labels[-1]) in ("G − E_elec", "F_vib"), labels
    assert y[-1] == pytest.approx((grid["g_eh"][i0] - E) * kcal), (labels, y)


def test_each_infrared_cell_carries_its_mark_at_the_share(
        real_water_probed, page, monkeypatch, web_client):
    """`web/spectra.md` § 2.1, § 3 (the user, 2026-11-30: "Yes, mark each
    column (Recommended)"): the PySCF water, free, its infrared the file's
    own -- a tenth typed in the box and *Update*: each IR cell its number in
    the words the door serves beside it and *inactive* after it where the
    door's mark at a tenth is false (its weakest band, some 9 % of the
    strongest), and the table's CSV each number as served, unrounded, and
    its mark under `ir_active_share_0.1`.  THE SILENT FAILURE: a PySCF
    infrared number whose mark is false read as active, or rounded away; the
    CSV's numbers or marks not the page's."""
    import csv
    import io
    from playwright.sync_api import expect
    from support.sidebar import WAIT_MS
    from support.spectra_page import spectrum_opened
    spectrum = _final(real_water_probed)
    with spectrum_opened(page, real_water_probed, monkeypatch.setenv):
        served = {m["index_1based"]: m for m in spectra_served(
            web_client, monkeypatch, spectrum, activity_share=0.1)["modes"]}
        assert {m["ir_active"] for m in served.values()} == {True, False}, \
            served      # a tenth leaves the weakest band inactive
        page.wait_for_selector("#modes-tbody tr", state="attached",
                               timeout=WAIT_MS)
        page.fill("#activity-share", "0.1")
        page.click("#view-update")
        for k, m in served.items():
            expect(page.locator(f"#mode-row-{k} td.ir-col")).to_have_text(
                m.get("ir_intensity_km_mol_words", "")
                + (" inactive" if m["ir_active"] is False else ""),
                timeout=WAIT_MS)
        with page.expect_download() as caught:
            page.click("#modes-csv-btn")
        table = list(csv.DictReader(io.StringIO(
            open(caught.value.path(), encoding="utf-8").read())))
    assert {int(r["index_1based"]): (float(r["ir_intensity_km_mol"]),
                                     r.get("ir_active_share_0.1"))
            for r in table} == {
        k: (m["ir_intensity_km_mol"], str(m["ir_active"]).lower())
        for k, m in served.items()}, table


def test_the_animation_stays_in_view_beside_the_views(real_water_vibration,
                                                      page, monkeypatch):
    """`web/spectra.md` § 3, § 4 (the user, 2026-11-19: "always keep the
    vibrationview visible ... when we pick from list/plot different modes"):
    the selected mode's animation stands in a column of its own beside the
    spectrum and the tabs and stays in view while the page scrolls down to the
    table; on a card too narrow for two columns it stacks between the spectrum
    and the tabs -- on the PySCF water vibration, in a window the pane
    scrolls in.

    THE SILENT FAILURE: the animation behind a tab of its own, or scrolled out
    of sight, so a mode picked from the table is not seen moving."""
    page.set_viewport_size({"width": 1400, "height": 900})
    box = lambda selector: page.locator(selector).first.bounding_box()
    from support.spectra_page import spectrum_opened
    with spectrum_opened(page, real_water_vibration, monkeypatch.setenv):
        beside = (box("#mode-viewer"), box(".modes-table-wrap"))
        page.locator('#modes-tbody tr[data-mode="2"]').click()
        # Down to the table, as the pane scrolls: the tab strip at its top.
        scrolled = page.locator(".app-content").evaluate(
            "(p) => { const tabs = document.querySelector('#mode-tabs');"
            "  p.scrollTop += tabs.getBoundingClientRect().top"
            "                 - p.getBoundingClientRect().top;"
            "  return p.scrollTop; }")
        held = (box("#mode-viewer"), box("#modes-tbody tr.active"),
                box(".app-content"))
        # 1100 wide, the projects sidebar docked: a panel under 52rem.
        page.set_viewport_size({"width": 1100, "height": 900})
        stacked = (box("#spectrum-section"), box(".spectra-mode-aside"),
                   box("#mode-tabs"))
    shown, rows = beside
    assert shown["x"] >= rows["x"] + rows["width"], (
        f"the animation is not beside the table: {shown} vs {rows}")
    viewer, row, pane = held
    inside = lambda b: (pane["y"] <= b["y"]
                        and b["y"] + b["height"] <= pane["y"] + pane["height"])
    assert scrolled > 0, "the page did not scroll down to the table"
    assert inside(row), f"the picked row is not in the pane: {row} in {pane}"
    assert inside(viewer), (
        f"the animation left the pane beside the row picked: {viewer} in {pane}")
    chart, mode, tabs = stacked
    assert (chart["y"] + chart["height"] <= mode["y"]
            and mode["y"] + mode["height"] <= tabs["y"]), (
        f"on a narrow card the animation is not between the spectrum and "
        f"the tabs: {chart}, {mode}, {tabs}")


def test_remembered_settings_show_in_their_controls(real_water_vibration, page,
                                                    monkeypatch, web_client):
    """`web/spectra.md` § 7: the view preferences "survive a page reload ...
    and are applied as they land as the person's own change would be: each
    control's readout, and what it drives" -- the animation's speed and size
    moved to their ends, kept, the page reloaded and the spectrum opened again.
    And the share the marks are taken at (§ 2.1, § 3; the user, 2026-11-30:
    "Yes, mark each column (Recommended)"): the box greyed at the door's
    default, a tenth typed and *Update*, each Raman cell of the PySCF water
    -- its activities as the file states them -- its number in the words
    the door serves beside it and *inactive* after it where it is no more
    than a tenth of the strongest, and the table's CSV the same marks under
    `raman_active_share_0.1`; after the reload the box holds the tenth and
    the cells their marks, and cleared, shows the default greyed again.
    And the page applies no rule of its own (§ 2.1; the user, 2026-12-02:
    "Server decides"): a share of 1.5 typed and *Update* is the server's
    refusal on the bar's line, in its words, the box named by its label as
    the page shows it, the cells as they were.  The
    water was probed at no mode (*Mode selection* `skip`): the probe's
    columns are not shown, nor its `has_es` in the CSV (§ 3).

    THE SILENT FAILURE: the animation running at its remembered speed and
    size under readouts saying 1.0x and 0.15 Å; a PySCF number whose
    channel's mark is false read as active, or rounded away beside it; a
    share typed and lost on reload, or the marks drawn at the default under
    a box saying the tenth; an empty box greyed with nothing, or a share
    typed before, after a reload; the page refusing a share in words of its
    own; five empty probe columns on a run that asked no probe."""
    import csv
    import io
    from playwright.sync_api import expect
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.sidebar import WAIT_MS, result_picked
    from support.spectra_page import spectrum_opened
    spectrum = on_label_at(real_water_vibration.attempt("freq"), ROLE_SPECTRA)
    raman = {m["index_1based"]: m["raman_activity_a4_amu"]
             for m in _read(spectrum)["modes"]}
    inactive = {k for k, v in raman.items() if v <= 0.1 * max(raman.values())}
    assert inactive, raman    # a tenth leaves the weakest band inactive

    def marked():
        words = {m["index_1based"]: m.get("raman_activity_a4_amu_words", "")
                 for m in spectra_served(web_client, monkeypatch, spectrum,
                                         activity_share=0.1)["modes"]}
        for k in raman:
            expect(page.locator(f"#mode-row-{k} td.raman-col")
                   .first).to_have_text(
                       words[k] + (" inactive" if k in inactive else ""),
                       timeout=WAIT_MS)

    kept = lambda r: ("workspace-storage/write" in r.url
                      and "results-spectra-ui-draft" in (r.request.post_data or ""))
    speed, size = page.locator("#anim-speed"), page.locator("#anim-amplitude")
    with spectrum_opened(page, real_water_vibration, monkeypatch.setenv):
        expect(page.locator("#activity-share")).to_have_attribute(
            "placeholder", "0.0001", timeout=WAIT_MS)
        page.fill("#activity-share", "1.5")
        page.click("#view-update")
        # THE DOOR'S REFUSAL AS THE PAGE DRAWS IT, its dash a dash
        # (`activity.read_share`; `ui-contract.md` § 12.1), the box named
        # by its label on the page as served (`web/spectra.md` § 2.1).
        from molbuilder.spectra.activity import read_share
        from support.pages import label_of
        share_box = label_of(web_client.get("/partials/spectra-inspector")
                             .get_data(as_text=True), "activity-share")
        with pytest.raises(ValueError) as refused:
            read_share(1.5, spell=lambda name: f"the {share_box} box")
        expect(page.locator("#view-status")).to_contain_text(
            str(refused.value).replace(" -- ", " \u2014 "), timeout=WAIT_MS)
        expect(page.locator("#modes-table th[data-col='homo_eq_ev']")
               ).to_be_hidden()
        page.fill("#activity-share", "0.1")
        with page.expect_response(kept, timeout=WAIT_MS):
            page.click("#view-update")
        marked()
        with page.expect_download() as caught:
            page.click("#modes-csv-btn")
        table = csv.DictReader(io.StringIO(
            open(caught.value.path(), encoding="utf-8").read()))
        assert {int(r["index_1based"]): r.get("raman_active_share_0.1")
                for r in table} == {
            k: ("false" if k in inactive else "true") for k in raman}
        assert "has_es" not in table.fieldnames, table.fieldnames
        ends = [float(s.get_attribute("max")) for s in (speed, size)]
        with page.expect_response(kept, timeout=WAIT_MS):
            for slider in (speed, size):
                slider.focus()
                page.keyboard.press("End")
        page.reload()
        result_picked(page, spectrum)
        page.wait_for_function(
            "(ends) => +document.querySelector('#anim-speed').value === ends[0]"
            "  && +document.querySelector('#anim-amplitude').value === ends[1]",
            arg=ends, timeout=WAIT_MS)
        expect(page.locator("#anim-speed-val")).to_have_text(f"{ends[0]:.1f}×")
        expect(page.locator("#anim-amplitude-val")).to_have_text(f"{ends[1]:.2f} Å")
        expect(page.locator("#activity-share")).to_have_value("0.1")
        marked()
        page.fill("#activity-share", "")
        expect(page.locator("#activity-share")).to_have_attribute(
            "placeholder", "0.0001")


def test_the_line_under_the_box_follows_the_size(real_water_vibration, page,
                                                 monkeypatch):
    """`web/spectra.md` § 4.2: the line under the viewer says how far the
    furthest atom moves "from rest" at the size drawn -- the Size slider moved
    to its end, the line's distance with it.

    THE SILENT FAILURE: the box drawing the motion twenty times larger under
    a line still quoting the old distance."""
    import re
    from playwright.sync_api import expect
    from support.spectra_page import spectrum_opened
    said = lambda: float(re.search(r"further than ([0-9.]+) Å",
                                   page.locator("#viewer-status").text_content())[1])
    size = page.locator("#anim-amplitude")
    with spectrum_opened(page, real_water_vibration, monkeypatch.setenv):
        expect(page.locator("#viewer-status")).to_contain_text("further than")
        before, start = said(), float(size.input_value())
        end = float(size.get_attribute("max"))
        size.focus()
        page.keyboard.press("End")
        expect(page.locator("#anim-amplitude-val")).to_have_text(f"{end:.2f} Å")
        expect(page.locator("#viewer-status")).not_to_contain_text(
            f"further than {before:.3f} Å")
        after = said()
    assert after == pytest.approx(before * end / start, rel=1e-2), (before, after)


def test_a_raman_spectrums_bands_are_each_modes_activity(real_water_vibration,
                                                          page, monkeypatch,
                                                          tmp_path):
    """`web/results.md` § 1.2, `model/datafiles.md` § 9.7: a PySCF water
    vibration asked for Raman -- its spectrum's Raman bands export each
    mode's activity at its frequency, the result file's, in angstrom^4/amu.
    THE SILENT FAILURE: the Raman lane exported scaled, or under another
    lane's name."""
    from molbuilder.postprocess import read_chart_data
    from support.pages import chart_exported
    from support.spectra_page import spectrum_opened
    run = real_water_vibration
    d = _read(_final(run))
    with spectrum_opened(page, run, monkeypatch.setenv):
        wrap = page.locator("#spectrum-chart-wrap")
        wrap.locator(".chart-export-open").wait_for(timeout=60000)
        path = chart_exported(page, wrap, "NetCDF", tmp_path)
    v = read_chart_data(path)["groups"]["raman_strength_ang4_per_amu"][
        "variables"]
    np.testing.assert_allclose(v["frequency_cm1"]["data"][0],
                               [m["frequency_cm1"] for m in d["modes"]])
    np.testing.assert_allclose(v["raman_strength_ang4_per_amu"]["data"][0],
                               [m["raman_activity_a4_amu"] for m in d["modes"]])


#: A FILE OF ANOTHER VERSION, a row each (`engines/vibration.md` § 6.1,
#: § 6.10, part 5, § 5.11, part 8): which run's file -- the SIESTA CO2's, or
#: the PySCF water's whose modes the probe ran on -- which of its files, the
#: version it is given -- what the run wrote, written again by the file's one
#: writer with its version set -- and the words its refusal says it in: the
#: version it states, the ones this molbuilder reads, and the way on.  The
#: JSON's own rows by the version number it states, a data file's by its
#: schema.  A schema-15 file holding a probe is refused by its content (§ 6.1:
#: the one translation reads only those holding none).
_ANOTHER_VERSION = {
    "a result a later molbuilder wrote": (
        "co2", ROLE_SPECTRA, 19,
        ("is schema 19", "written by a later molbuilder",
         "reads schema 18, 17 and 16, and 15 without a probe",
         "open it with the molbuilder that wrote it")),
    "a result written before 2.79.0": (
        "co2", ROLE_SPECTRA, 14,
        ("is schema 14", "written by a molbuilder before 2.79.0 (2026-11-23)",
         "reads schema 18, 17 and 16, and 15 without a probe",
         "run the vibration again")),
    "a probed result written at schema 15": (
        "probed", ROLE_SPECTRA, 15,
        ("is schema 15", "pushed each mode a fixed length",
         "run the vibration again")),
    "its data file, written before 2.79.0": (
        "co2", ROLE_SPECTRA_DATA, "molbuilder/spectra-data@10",
        ("molbuilder/spectra-data@10", "molbuilder/spectra-data@14",
         "run the vibration again")),
    "a probed result's data file written at @11": (
        "probed", ROLE_SPECTRA_DATA, "molbuilder/spectra-data@11",
        ("molbuilder/spectra-data@11", "pushed each mode a fixed length",
         "run the vibration again")),
    "its optical calls' file, written before 2.72.3": (
        "co2", ROLE_OPTICAL, "molbuilder/optical-data@4",
        ("molbuilder/optical-data@4", "reads molbuilder/optical-data@6",
         "run the vibration again")),
}


@pytest.mark.parametrize("row", list(_ANOTHER_VERSION))
def test_a_file_of_another_version_is_refused_by_that_version(
        row, real_co2_vibration, real_water_probed, web_client, tmp_path,
        monkeypatch):
    """`engines/vibration.md` § 6.1, § 6.7, § 6.10, part 5, § 5.11, part 8:
    each of a vibration's files reads its own version alone (the user's
    decision, 2026-11-26: every result before 2.79.0 stops opening, its run
    made again) -- and schema 16 and `@12`, read with no force constants (the
    user, 2026-11-28), and 15 and `@11` only where no mode holds a probe
    (the user, 2026-11-27): those read as
    `test_an_older_file_reads_with_no_force_constants_and_isotopes_refused`
    holds.  What the run's writer wrote, its version set, is
    refused by
    name, in words naming its version, the one this molbuilder reads and the
    way on -- the result through the load door, a 422 `schema_mismatch`
    carrying the two versions and the sentence the page prints, and through
    the atom index door (`postprocess.atom_index_map`, `molbuilder
    atom-index`); its data file and the optical calls' file through the
    readers a person's script takes (`postprocess.read_spectra_data`,
    `read_optical_data`).  A data file's version is set where its one writer
    states it (`DATA_SCHEMA`), the payload the run's own: a file the writer
    builds in memory does not open again to be edited.  THE SILENT FAILURE:
    a file an older molbuilder
    wrote read as if it were this one's -- its numbers taken, a block it
    lacks read as not computed -- or refused without saying what to do; and
    a result only a newer molbuilder reads refused as a malformed field
    (400 `field`), the reader's own gate gone.  One rule, a row per file and
    direction (`process/testing.md` § 3b, § 6)."""
    from conftest import point_the_one_door_at
    from molbuilder.postprocess import read_optical_data
    from molbuilder.postprocess import read_spectra_data as script_reads
    from molbuilder.spectra import datafile, optical_data
    from molbuilder.spectra.datafile import SpectraDataError
    from molbuilder.spectra.optical_data import OpticalDataError
    which, role, version, words = _ANOTHER_VERSION[row]
    final = _final({"co2": real_co2_vibration,
                    "probed": real_water_probed}[which])
    written = {ROLE_SPECTRA: final, ROLE_SPECTRA_DATA: _data_file(final),
               ROLE_OPTICAL: on_label_at(final.parent, ROLE_OPTICAL)}[role]
    path = point_the_one_door_at(tmp_path, monkeypatch.setenv) / written.name
    if role == ROLE_SPECTRA:
        path.write_text(json.dumps({**_read(written),
                                    "schema_version": version}),
                        encoding="utf-8")
        with pytest.raises(SpectraJsonSchemaError) as refused:
            parse_spectra_json(path)
        assert (refused.value.expected, refused.value.actual) == (
            SCHEMA_VERSION, version)
        r = web_client.post("/api/spectra/load", json={"path": str(path)})
        said = r.get_json()
        assert r.status_code == 422, said
        assert (said["ok"], said["kind"]) == (False, "schema_mismatch"), said
        assert (said["expected_version"], said["actual_version"]) == (
            SCHEMA_VERSION, version), said
        # THE ATOM INDEX DOOR reads it by the same version, in the same
        # words (`model/overview.md` § 2.2b).
        from molbuilder.postprocess import atom_index_map
        with pytest.raises(ValueError) as by_index:
            atom_index_map(path)
        for word in words:
            assert word in str(by_index.value), (word, str(by_index.value))
        sentence = said["error"]
    elif role == ROLE_SPECTRA_DATA:
        monkeypatch.setattr(datafile, "DATA_SCHEMA", version)
        # AN `@11` FILE WAS WRITTEN WITH ITS RESULT AT SCHEMA 15.
        payload = {**_read(final), **(
            {"schema_version": 15}
            if version == datafile.OLD_PROBE_DATA_SCHEMA else {})}
        write_spectra_payload(payload, path.with_name(final.name))
    else:
        # THE OPTICAL CALLS' PAYLOAD, as its reader gives it back, and the
        # engine the run's result states (the file says it in its source).
        payload = {**optical_data.read_optical_data(written),
                   "engine": _read(final)["engine"]}
        monkeypatch.setattr(optical_data, "DATA_SCHEMA", version)
        optical_data.write_optical_data(payload, path)
    if role != ROLE_SPECTRA:
        reader, error = {ROLE_SPECTRA_DATA: (script_reads, SpectraDataError),
                         ROLE_OPTICAL: (read_optical_data, OpticalDataError)
                         }[role]
        with pytest.raises(error) as refused:
            reader(path)
        sentence = str(refused.value)
    assert path.name in sentence, sentence
    for word in words:
        assert word in sentence, (word, sentence)


#: THE OLDER VERSIONS READ, a row each (`engines/vibration.md` § 6.1,
#: § 6.10, part 5): which run's result -- the SIESTA CO2's, no mode probed, or
#: the PySCF water's whose modes the probe ran on -- which of its files,
#: and the version it states -- the JSON's number, a data file's schema written
#: with its result's -- with no force constants, as no file before 2.91.0
#: states: the JSON without the key, the data file without the variable or its
#: axes.
_TRANSLATED = {
    "a result written at schema 16": ("co2", ROLE_SPECTRA, 16, None),
    "its data file written at @12": (
        "co2", ROLE_SPECTRA_DATA, 16, "molbuilder/spectra-data@12"),
    "a probed result written at schema 16": (
        "probed", ROLE_SPECTRA, 16, None),
    "a probed result's data file written at @12": (
        "probed", ROLE_SPECTRA_DATA, 16, "molbuilder/spectra-data@12"),
    "a result written at schema 15": ("co2", ROLE_SPECTRA, 15, None),
    "its data file written at @11": (
        "co2", ROLE_SPECTRA_DATA, 15, "molbuilder/spectra-data@11"),
}


@pytest.mark.parametrize("row", list(_TRANSLATED))
def test_an_older_file_reads_with_no_force_constants_and_isotopes_refused(
        row, real_co2_vibration, real_water_probed, web_client, tmp_path,
        monkeypatch):
    """`engines/vibration.md` § 6.1, § 6.10, part 5,
    `execution/job-contracts.md` § 6.1, the translations: a result written at
    schema 16 -- and its data file at `@12` -- states no force constants,
    and is read as 17 with none (the user, 2026-11-28: *"Read them, isotopes
    refused"*); one written at 15 -- `@11` -- whose every mode states no probe
    reads the same (the user, 2026-11-27: *"Read those without an old probe"*):
    by the result's reader, its data file's, the load door
    and `postprocess.vibration`, its modes as stored -- and the modes at other
    masses refused by name, in the run-again words; a probed result at 16 read
    with its probe.  The run's own result, as the older version states it: its
    force constants taken out -- the JSON's key, the data file's variable
    and its two axes, the writer's table without them, and the polarizability's
    table emptied alike -- its optical calls' citation stating no Raman step,
    and read with the force-constant displacement's, the only rule there was --
    its version the one 2.79.0-2.90.1 wrote.  THE SILENT FAILURES: every result written before refused for a
    block it does not hold, or a probed one for the probe 2.89.0 wrote; or
    its stored modes taken for an isotope's, re-weighted where the
    whole-body motions removed are its own masses'."""
    import netCDF4
    from conftest import point_the_one_door_at
    from molbuilder.postprocess import vibration
    from molbuilder.sidecars.spectra import read_vibration_result
    from molbuilder.spectra import datafile
    which, role, version, schema = _TRANSLATED[row]
    final = _final({"co2": real_co2_vibration,
                    "probed": real_water_probed}[which])
    path = point_the_one_door_at(tmp_path, monkeypatch.setenv) / final.name
    payload = {**{k: v for k, v in _read(final).items()
                  if k != "hessian_eh_per_bohr2"},
               "schema_version": version}
    # ...AND NO RAMAN STEP, which no file before 2.92.0 states.
    if payload.get("optical"):
        payload["optical"] = {k: v for k, v in payload["optical"].items()
                              if k != "step"}
    if role == ROLE_SPECTRA:
        path.write_text(json.dumps(payload), encoding="utf-8")
    else:
        monkeypatch.setattr(datafile, "DATA_SCHEMA", schema)
        monkeypatch.setattr(datafile, "FORCE_CONSTANT_VARS", ())
        monkeypatch.setattr(datafile, "POLARIZABILITY_VARS", ())
        write_spectra_payload(payload, path)
        path = _data_file(path)
        with netCDF4.Dataset(str(path)) as ds:
            assert not {"hessian_eh_per_bohr2", "force_free_atom",
                        "force_xyz"} & set(ds["modes"].variables)
            assert not {"polarizability_ang3", "field_xyz"} & set(
                ds["equilibrium"].variables)
        # ...HANDED BACK AS WRITTEN, its keys its version's
        # (`model/datafiles.md` § 9.0.7): no force constants stated.
        stated = datafile.read_spectra_data(path)
        assert stated["schema_version"] == version
        assert "hessian_eh_per_bohr2" not in stated, sorted(stated)
    got = read_vibration_result(path)
    assert got.schema_version == SCHEMA_VERSION
    assert got.hessian_eh_per_bohr2 is None
    if which == "co2":
        # ITS OPTICAL CALLS TAKEN BY THE FORCE-CONSTANT DISPLACEMENT, the
        # only rule there was (`vibration.STEP_BEFORE_THE_CHOICE`).
        assert got.optical["step"] == {"rule": "force_constant_step",
                                       "zero_point_fraction": None}, \
            got.optical
    assert len(got.modes) == len(payload["modes"])
    assert [m.electronic_structure is not None for m in got.modes] == [
        m.get("electronic_structure") is not None for m in payload["modes"]]
    if role == ROLE_SPECTRA:
        r = web_client.post("/api/spectra/load", json={"path": str(path)})
        assert r.status_code == 200, r.get_json()
        assert r.get_json()["results"]["schema_version"] == SCHEMA_VERSION
    v = vibration(path)
    assert [m.frequency_cm1 for m in v.modes] == [
        m["frequency_cm1"] for m in payload["modes"]]
    free = v.free_atom_idxs[0]
    with pytest.raises(ValueError) as refused:
        v.with_masses({free: 2.0 * float(v.masses_amu[free])})
    assert str(refused.value) == (
        "the result stores no force constants: it was written before "
        "molbuilder 2.91.0 kept them -- run the vibration again")


#: A FILE WRITTEN BEFORE THE RAMAN STEP WAS A CHOICE, a row each
#: (`engines/vibration.md` § 6.1, § 6.10, part 5, § 5.11, part 8): the SIESTA
#: CO2's result at schema 17, its data file at `@13`, its optical calls' file
#: at `@5` -- the run's own, written as 2.91.0 stated them: no Raman step in
#: the citation or the settings.
_BEFORE_THE_STEP = {
    "a result written at schema 17": (ROLE_SPECTRA, 17),
    "its data file written at @13": (ROLE_SPECTRA_DATA,
                                     "molbuilder/spectra-data@13"),
    "its optical calls' file written at @5": (ROLE_OPTICAL,
                                              "molbuilder/optical-data@5"),
}


@pytest.mark.parametrize("row", list(_BEFORE_THE_STEP))
def test_a_file_before_the_raman_step_reads_under_the_force_constant_step(
        row, real_co2_vibration, web_client, tmp_path, monkeypatch):
    """`engines/vibration.md` § 6.1, § 6.10, part 5,
    `execution/job-contracts.md` § 6.1, the translations: a SIESTA result
    written at schema 17, its data file at `@13` and its optical calls' file at
    `@5` state no Raman step -- every optical call of theirs was pushed by the
    force-constant displacement, the only rule there was -- and read as 18,
    `@14` and `@6` with that step stated; the Raman view derived from such a
    result states it.  The files as 2.91.0 wrote them: the writers' tables for
    what it did not state emptied -- the polarizability's variable and axes,
    the step's rule and fraction -- their absence asserted.  THE SILENT
    FAILURE: every SIESTA result before the step was a choice refused, or read
    with no step a reader can state."""
    import netCDF4
    from conftest import point_the_one_door_at
    from molbuilder.sidecars.spectra import read_vibration_result
    from molbuilder.spectra import datafile, optical_data
    role, version = _BEFORE_THE_STEP[row]
    fc_step = {"rule": "force_constant_step", "zero_point_fraction": None}
    final = _final(real_co2_vibration)
    home = point_the_one_door_at(tmp_path, monkeypatch.setenv)
    payload = _read(final)
    payload = {**payload, "schema_version": 17, "optical": {
        k: v for k, v in payload["optical"].items() if k != "step"}}
    if role == ROLE_OPTICAL:
        written = on_label_at(final.parent, ROLE_OPTICAL)
        older = {**optical_data.read_optical_data(written),
                 "engine": payload["engine"]}
        # THE WRITER'S STEP EMPTIED -- its rule's attribute and its
        # fraction's table -- as 2.91.0's writer had neither.
        monkeypatch.setattr(optical_data, "DATA_SCHEMA", version)
        monkeypatch.setattr(optical_data, "step_attrs", lambda step: {})
        monkeypatch.setattr(optical_data, "RAMAN_STEP_VARS", ())
        path = home / written.name
        optical_data.write_optical_data(older, path)
        with netCDF4.Dataset(str(path)) as ds:
            assert "step_rule" not in ds["settings"].ncattrs()
            assert "zero_point_fraction" not in ds["settings"].variables
        assert optical_data.read_optical_data(path)["settings"]["step"] == \
            fc_step
        return
    path = home / final.name
    if role == ROLE_SPECTRA:
        path.write_text(json.dumps(payload), encoding="utf-8")
    else:
        monkeypatch.setattr(datafile, "DATA_SCHEMA", version)
        monkeypatch.setattr(datafile, "POLARIZABILITY_VARS", ())
        write_spectra_payload(payload, path)
        path = _data_file(path)
        with netCDF4.Dataset(str(path)) as ds:
            assert not {"polarizability_ang3", "field_xyz"} & set(
                ds["equilibrium"].variables)
    got = read_vibration_result(path)
    assert got.schema_version == SCHEMA_VERSION
    assert got.optical["step"] == fc_step, got.optical
    if role == ROLE_SPECTRA:
        # THE VIEW of it, beside its own optical calls' file.
        (home / on_label_at(final.parent, ROLE_OPTICAL).name).write_bytes(
            on_label_at(final.parent, ROLE_OPTICAL).read_bytes())
        served = spectra_served(web_client, monkeypatch, path,
                                raman={"laser_nm": 633.0})
        assert served["raman"]["step"] == fc_step, served


def test_a_results_modes_read_whatever_sign_or_turn_its_solver_gave(
        real_co2_vibration, tmp_path):
    """`engines/vibration.md` § 6.6, § 6.7: the check on read compares the
    stored modes with the force constants' by what neither an eigenvector's
    sign nor a degenerate set's turn changes -- two machines' eigensolvers
    may answer either.  The road's CO2, its bend pair (degenerate to the
    engine's precision) turned by 0.6 rad within itself and a stretch's
    sign flipped, written by the one writer (its derived values with them):
    it reads, its modes as written.  THE SILENT FAILURE: a check comparing
    each eigenvector directly, refusing a result another machine's solver
    wrote."""
    from molbuilder.spectra.normal_modes import display_form
    payload = _read(_final(real_co2_vibration))
    modes = payload["modes"]
    a, b = (np.asarray(modes[k]["eigenvector_canonical"]) for k in (0, 1))
    c, s = math.cos(0.6), math.sin(0.6)
    turned = {0: c * a + s * b, 1: -s * a + c * b,
              2: -np.asarray(modes[2]["eigenvector_canonical"])}
    for k, rows in turned.items():
        modes[k]["eigenvector_canonical"] = rows.tolist()
        modes[k]["eigenvector_display"] = display_form([rows])[0].tolist()
    path = tmp_path / compose("turned", ROLE_SPECTRA)
    write_spectra_payload(payload, path)
    got = parse_spectra_json(path)
    for k, rows in turned.items():
        np.testing.assert_array_equal(got.modes[k].eigenvector_canonical,
                                      rows)


# --------------------------------------------------------------------- #
#  An imaginary mode (science)                                           #
# --------------------------------------------------------------------- #


def test_an_imaginary_mode_stays_negative_and_has_no_amplitude(
        real_water_linear, web_client, monkeypatch):
    """`engines/vibration.md` § 6.3, § 4.7: SCIENCE.  Water drawn straight is a
    saddle by symmetry, so a run reaches it: its two bends imaginary and equal,
    moving the hydrogens off the axis; its two stretches real, along it; both
    kinds in one file.  Sign and flag travel together -- drop the sign, and a
    saddle reads as an ordinary vibration -- through the writer, the reader and
    the load door; an imaginary mode has no zero-point amplitude, no thermal
    spread, no frame set, and is left out of the thermochemistry and counted.
    `null` here, never a number made of `sqrt` of a negative.

    MUTATION THIS MUST FAIL AGAINST: an `abs()` of the frequency anywhere on
    that road; the has_imag flag not read."""
    path = _final(real_water_linear)
    d = _read(path)
    got = parse_spectra_json(path)
    served = spectra_served(web_client, monkeypatch, path, temperature_k=298.15)
    freqs = [m["frequency_cm1"] for m in d["modes"]]
    assert freqs == sorted(freqs)
    assert freqs[0] < 0 and freqs[1] < 0 and 0 < freqs[2] < freqs[3], freqs
    assert freqs[0] == pytest.approx(freqs[1], rel=1e-3), freqs
    assert d["thermo"]["n_imag_excluded"] == 2
    for k, row in enumerate(d["modes"]):
        imaginary = k < 2
        moved = np.asarray(row["eigenvector_canonical"])
        # THE MOLECULE LIES ALONG X: a bend moves nothing along it, a stretch
        # nothing across it.
        along = float((moved[:, 0] ** 2).sum() / (moved ** 2).sum())
        assert (along < 1e-6 if imaginary else along > 1 - 1e-6), (k, along)
        for said in (row, served["modes"][k]):
            assert said["has_imag"] is imaginary
            assert said["frequency_cm1"] == freqs[k]
        assert got.modes[k].has_imag is imaginary
        assert got.modes[k].frequency_cm1 == freqs[k]
        if imaginary:
            assert row["zero_point_amplitude_amu12_ang"] is None
            assert row["zero_point_displacement_ang"] is None
            assert served["modes"][k]["thermal_spread_amu12_ang"] is None
            assert served["modes"][k]["frameset"] is None
        else:
            assert row["zero_point_amplitude_amu12_ang"] > 0
            assert served["modes"][k]["thermal_spread_amu12_ang"] > 0
            assert served["modes"][k]["frameset"] is not None


# --------------------------------------------------------------------- #
#  The probe (`engines/vibration.md` § 6.11, part 4)                    #
# --------------------------------------------------------------------- #


def _sigma_codata(nu_cm1: float, temperature_k: float) -> float:
    """A mode's thermal spread ``Q_zp sqrt(2n + 1)``, amu^1/2.Å, from
    CODATA (`science/vibrational-averaging.md` § 2a)."""
    from scipy import constants as codata
    omega = 2.0 * math.pi * codata.c * nu_cm1 * 100.0
    amu = codata.physical_constants["atomic mass constant"][0]
    q_zp = math.sqrt(codata.hbar / (2.0 * omega) / amu) * 1e10
    n = 1.0 / math.expm1(codata.h * codata.c * nu_cm1 * 100.0
                         / (codata.k * temperature_k))
    return q_zp * math.sqrt(2.0 * n + 1.0)


def test_a_probes_nodes_are_its_states_and_its_physics_holds(
        real_water_probed):
    """`engines/vibration.md` § 4.8, § 6.11, part 4: a probed mode's block as a
    real run wrote it -- its nodes the thermal state's Gauss-Hermite rule at
    the probe's temperature, 0 and +-sqrt(3) sigma(T) at 2/3, 1/6, 1/6, from
    the file's own frequency, sigma from CODATA; node 0 the equilibrium's own
    SCF and window; read back typed as written.  And the physics a check of
    the code against its formulas cannot see: the bend, stiff against kT,
    costs the energy the harmonic picture says at its nodes -- a harmonicity
    within a few percent of 1 (measured 0.997 at its 300 K nodes); the
    antisymmetric stretch's two sides are mirror images, its frontier levels
    marked `noise` and their even part's share null (the raw ratio measured
    5.2e4 for its HOMO).  THE SILENT FAILURE: nodes at a temperature or width
    nobody stated; a share shaped like a number, made of SCF noise."""
    from molbuilder.postprocess import vibration
    path = _final(real_water_probed)
    d = _read(path)
    got = parse_spectra_json(path)
    v = vibration(path)
    eq = d["equilibrium"]
    for row, mode in zip(d["modes"], got.modes):
        block = row["electronic_structure"]
        if block is None:
            assert mode.electronic_structure is None
            assert v.mode(row["index_1based"]).probe is None
            continue
        assert block["state"]["temperature_k"] == 300.0
        sigma = _sigma_codata(row["frequency_cm1"], 300.0)
        np.testing.assert_allclose(block["q_amu12_ang"],
                                   [0.0, math.sqrt(3) * sigma,
                                    -math.sqrt(3) * sigma], rtol=1e-6)
        np.testing.assert_allclose(block["weights"], [2 / 3, 1 / 6, 1 / 6],
                                   rtol=1e-9)
        assert block["scf_energies_eh"][0] == eq["scf_energy_eh"]
        lo = eq["homo_idx"] - block["homo_index_in_window"]
        window = block["mo_energies_eh"][0]
        assert window == eq["mo_energies_eh"][lo:lo + len(window)]
        assert all(e is not None for e in block["scf_energies_eh"]), block
        typed = mode.electronic_structure
        assert typed.scf_energies_eh == block["scf_energies_eh"]
        assert typed.mo_energies_eh == block["mo_energies_eh"]
    homo = d["modes"][0]["electronic_structure"]["homo_index_in_window"]
    bend, stretch = v.mode(1).probe, v.mode(3).probe
    assert bend.harmonicity == pytest.approx(1.0, abs=0.03), bend.harmonicity
    assert bend.marks[homo] is None and bend.even_share[homo] is not None
    for k in (homo, homo + 1):
        assert stretch.marks[k] == "noise", (k, stretch.marks)
        assert stretch.even_share[k] is None
        assert stretch.noise_ratio[k] < 1.0, stretch.noise_ratio
        assert stretch.slope_eh_per_amu12_ang[k] == pytest.approx(0.0,
                                                                  abs=1e-3)


def test_the_probe_stays_with_the_runs_own_modes(real_water_probed):
    """`engines/vibration.md` § 6.11, part 6: the probe's nodes were placed
    along the run's own modes, so a mode at other masses has none -- the
    probed water's hydrogen at index 1 made deuterium, HOD, no mode then
    with a probe -- while an atom given the mass it has changes no free
    atom's mass (the one rule of "at other masses"), so every mode is kept
    as it is, its probe with it.  THE SILENT FAILURES: a probe carried onto
    a mode it was never computed along, its nodes another pattern's; and
    the probe dropped where no mode changed."""
    from molbuilder.postprocess import vibration
    from support.model_vibration import M_D
    v = vibration(_final(real_water_probed))
    probed = [m.index_1based for m in v.modes if m.probe is not None]
    assert probed == [1, 3]
    hod = v.with_masses({1: M_D})
    assert [m.index_1based for m in hod.modes if m.probe is not None] == []
    same = v.with_masses({1: float(v.masses_amu[1])})
    assert [m.index_1based for m in same.modes
            if m.probe is not None] == probed
    for k in probed:
        assert same.mode(k).probe.average_eh == v.mode(k).probe.average_eh


def test_the_load_door_serves_each_probed_modes_view(
        real_water_probed, web_client, monkeypatch):
    """`engines/vibration.md` § 6.11, part 4 and part 9, item 5;
    `web/spectra.md` § 3.1: the load door serves each probed mode's probe --
    the record's values and the views across the nodes -- as
    `postprocess.vibration`'s mode answers them, the bond line in what it
    says -- and a mode the run did not probe none; the page draws them and
    computes nothing.  THE SILENT FAILURE: a page
    deriving a coupling the server never served, or a view of another
    mode's."""
    from molbuilder.postprocess import vibration
    path = _final(real_water_probed)
    v = vibration(path)
    served = spectra_served(web_client, monkeypatch, path)
    for mode in served["modes"]:
        probe = v.mode(mode["index_1based"]).probe
        if probe is None:
            assert "probe" not in mode
            continue
        view = mode["probe"]
        for key in ("q_amu12_ang", "weights", "average_eh", "shift_eh",
                    "marks", "slope_eh_per_amu12_ang", "coupling_eh",
                    "huang_rhys", "even_share", "noise_ratio"):
            assert view[key] == list(getattr(probe, key)), key
        assert view["harmonicity"] == probe.harmonicity
        assert view["largest_move_ang"] == probe.largest_move_ang
        assert view["said"] == list(probe.said)
        assert view["temperature_k"] == 300.0


def test_a_stored_probe_average_its_node_energies_contradict_is_refused(
        real_water_probed, tmp_path):
    """§ 6.6, § 6.7, § 6.11, part 4: the probe's average over the state is
    written beside the node energies it comes from and checked on read; a
    file whose stored average its own energies contradict is refused by name,
    the mode, the key and the orbital said.  The run's file edited by hand,
    the one way to show it: no writer states a value its inputs contradict.
    THE SILENT FAILURE: an average taken on trust that its own node energies
    do not give."""
    from molbuilder.sidecars.spectra import SpectraJsonFieldError
    payload = _read(_final(real_water_probed))
    block = payload["modes"][0]["electronic_structure"]
    block["average_eh"][2] += 1e-3
    path = tmp_path / _final(real_water_probed).name
    path.write_text(json.dumps(payload))
    with pytest.raises(SpectraJsonFieldError,
                       match=r"mode 1: electronic_structure\.average_eh\[2\] "
                             r"is .*, its derivation"):
        parse_spectra_json(path)


# --------------------------------------------------------------------- #
#  Numbers as the engine gave them                                       #
# --------------------------------------------------------------------- #


def test_the_engines_numbers_reach_their_keys_unrounded(real_water_probed):
    """`engines/vibration.md` § 6.4: *"what is ours is that it reaches the right
    key in the right unit, unrounded"*.  The equilibrium energy is the number
    the deck printed from the same variable, and a double's digits are all
    there: the ~10⁻⁵ eV shifts the tab reports are differences of numbers of
    order 10, so a `%.6f`, a float32 cast or a `round()` on write destroys the
    quantity while leaving every value looking plausible -- and, since the
    reader reads what was rounded, nothing else in this module can see it."""
    from molbuilder.runs import run_of
    d = _read(_final(real_water_probed))
    eq = d["equilibrium"]
    said = run_of(real_water_probed.attempt("freq")).stdout.read_text(
        errors="replace")
    assert f"E = {eq['scf_energy_eh']:.10f} Ha" in said
    assert round(eq["scf_energy_eh"], 12) != eq["scf_energy_eh"]
    assert any(round(e, 12) != e for e in eq["mo_energies_eh"])
    assert any(float(np.float32(e)) != e for e in eq["mo_energies_eh"])


def test_a_character_beyond_ascii_travels_as_written(real_water_held, tmp_path):
    """§ 6.8: the file is UTF-8 and states cm⁻¹ and Å as they are, for a person
    who opens it: a run's Methods paragraph, read and written again, holds them
    verbatim, no `\\uXXXX` in the file."""
    path = _final(real_water_held)
    methods = _read(path)["methods_text"]
    beyond = sorted({c for c in methods if ord(c) > 127})
    assert beyond, "the paragraph states no such character: a test of nothing"
    again = tmp_path / path.name
    dump_spectra_json(parse_spectra_json(path), again)
    for text in (path.read_text(encoding="utf-8"),
                 again.read_text(encoding="utf-8")):
        assert all(c in text for c in beyond), beyond
        assert "\\u" not in text


def test_the_writer_refuses_a_number_json_cannot_hold_and_keeps_the_file(
        real_water_probed, tmp_path):
    """§ 6.8: *"no `NaN`: a non-finite number is refused before the file is
    written"* -- an SCF that diverged stops the writer, and what was on disk
    stays whole, with no temporary file beside it: a live reader meets the
    prior version or the new one, never a half-written file.  One rule, one
    example (`process/testing.md` § 3b)."""
    result = parse_spectra_json(_final(real_water_probed))
    path = tmp_path / _final(real_water_probed).name
    dump_spectra_json(result, path)
    before = path.read_bytes()
    result.equilibrium_scf_eh = float("nan")
    with pytest.raises(ValueError):
        dump_spectra_json(result, path)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [path.name, _data_file(path).name])


# --------------------------------------------------------------------- #
#  What the load door serves when asked                                  #
# --------------------------------------------------------------------- #


def test_a_channel_the_run_never_asked_has_no_band_answer(
        real_water_probed, web_client, monkeypatch):
    """`web/web-api.md`, the load route's ``bands``; `web/spectra.md` § 3.3;
    `spectra/activity.py`: *Not-computed is not silent*.  Free water, its
    infrared asked -- the default -- and its Raman not: its infrared channel
    answers whether it holds a band, in the rule's word; its Raman channel,
    which no mode states, answers nothing -- ``null`` -- so the chart's lane
    says *not computed*, never a rule's word for strengths that were never
    computed.  THE SILENT FAILURE (2.92.0's second review round): a lane of
    a channel the run never asked saying *no real strength*, as if its modes
    had been computed imaginary -- the default PySCF run's Raman lane."""
    from molbuilder.spectra.activity import FOUND_WORDS
    path = _final(real_water_probed)
    d = _read(path)
    assert (d["phase_ir"], d["phase_raman"]) == ("complete", "not requested")
    bands = spectra_served(web_client, monkeypatch, path)["bands"]
    assert bands["raman"] is None, bands
    assert bands["ir"]["holds_a_band"] is True, bands
    assert bands["ir"]["found"] in FOUND_WORDS, bands


def test_the_thermal_spread_is_served_at_the_temperature_asked(
        real_water_probed, web_client, monkeypatch):
    """`web/spectra.md` § 4.1: the load door serves each mode's thermal spread
    at the request's `temperature_k`, says the temperature back, and the tab
    computes nothing: `sigma = Q_zp sqrt(coth(hbar omega / 2 k_B T))`
    (`science/vibrational-averaging.md` § 2); asked for no temperature, no mode
    carries the key.  The contract's own table of the formula is
    `spectra/test_what_a_temperature_means.py`'s.  The silent failure: a page drawing a thermal
    size the server never derived, or one at another temperature."""
    from molbuilder.constants import CM1_KELVIN
    path = _final(real_water_probed)
    d = _read(path)
    kelvin = 1500.0
    served = spectra_served(web_client, monkeypatch, path, temperature_k=kelvin)
    assert served["temperature_k"] == kelvin
    for row, mode in zip(d["modes"], served["modes"]):
        x = row["frequency_cm1"] * CM1_KELVIN / (2.0 * kelvin)
        assert mode["thermal_spread_amu12_ang"] / \
            row["zero_point_amplitude_amu12_ang"] == pytest.approx(
                math.sqrt(1.0 / math.tanh(x)), rel=1e-12)
    served = spectra_served(web_client, monkeypatch, path)
    assert "temperature_k" not in served
    assert all("thermal_spread_amu12_ang" not in m for m in served["modes"])


@pytest.mark.parametrize("asked, chain", [
    ({"temperature_k": 1000.0}, chains.thermal(temperature_k=1000.0)),
    ({"quanta": 2}, chains.level(2)),
    ({"mean_quanta": 0.5}, chains.thermal(mean_quanta=0.5))],
    ids=["thermal", "n quanta", "mean quanta"])
def test_what_a_frame_sets_state_means_is_served_as_the_script_says_it(
        real_water_probed, web_client, monkeypatch, asked, chain):
    """`web/spectra.md` § 4.3: at the frame-set dialog's state the load door
    serves each mode's readout for each frame count, says the state back,
    and a notebook's door (`molbuilder.postprocess.outermost_move`), given
    the chain a script writes for the dialog's choice
    (`engines/vibration-frames.md` § 6), answers the same outermost
    move.  The closed forms of each state are
    `tests/test_vibration_frames.py`'s, the contract's own table
    `spectra/test_what_a_temperature_means.py`'s.  The silent failure: a dialog whose numbers
    are not the frames the doors write, or a script told another."""
    from molbuilder.postprocess import outermost_move
    from molbuilder.vibration import OFFERED_NODES
    path = _final(real_water_probed)
    served = spectra_served(web_client, monkeypatch, path,
                            frameset_state=asked)
    assert served["frameset_state"] == asked
    for mode in served["modes"]:
        said = mode["frameset"]
        assert said["spread_amu12_ang"] == pytest.approx(
            said["spread_over_zero_point"]
            * mode["zero_point_amplitude_amu12_ang"], rel=1e-12)
        # WHAT IT HOLDS IN THE ONE WORDING the command line prints too
        # (§ 4.3): its spread against its zero-point amplitude, four figures.
        assert said["holds"].endswith(
            f"its spread is {said['spread_over_zero_point']:.4g} times its "
            f"zero-point amplitude"), said["holds"]
        for nodes in OFFERED_NODES:
            assert said["outermost_move_ang"][str(nodes)] == outermost_move(
                path, mode=mode["index_1based"], chain_or_distribution=chain,
                nodes=nodes)


def test_write_frame_set_asks_the_state_and_writes_it(
        page, real_water_probed, monkeypatch):
    """`web/spectra.md` § 4.3 (the user's decision, `engines/vibration.md`
    § 6.11, part 9, item 2): *Write frame set…* asks which state the frames
    sample -- thermal with its temperature box, n quanta with its number --
    its note saying what the state in the fields means and what its
    straight line does to each bond (`engines/vibration-frames.md` § 4.1),
    the answer the bond check's numbers too, a field
    that holds none said in its words, the dialog anchored at its top; many
    quanta (beyond 1 eV in the mode, the user's choice of 2026-11-24) asked
    to confirm, a No writing nothing; the set written is that state's.  The
    silent failures: a field another state needs left asking, a note of a
    state no longer in the fields, a note that shrinks and lifts *Next*
    under the pointer, a set far outside the harmonic picture written
    unsaid, or one written at the temperature the box still held; the
    folder written into announced in a spelling no subscriber compares
    (`projects/state.js` folderKey, an absolute path), so the sidebar never
    shows the pair just written."""
    from playwright.sync_api import expect
    from molbuilder.frameset import read
    from molbuilder.workingcopy_structure import StructureCodec
    from support.pages import where_and_name_answered
    from support.spectra_page import spectrum_opened
    run = real_water_probed
    project = run.tree.resolve() / "P"

    def opened():
        """The dialog for mode 1 -- the water's bend, 0.2 eV a quantum."""
        page.locator("#frameset-btn").click()
        dialog = page.locator("dialog.mb-dialog").last
        expect(dialog).to_have_class(re.compile(r"\bmb-dialog-follows\b"))
        return dialog

    with spectrum_opened(page, run, monkeypatch.setenv):
        page.wait_for_selector("#modes-tbody tr", state="attached",
                               timeout=60000)
        page.locator('#modes-tbody tr[data-mode="1"]').click()
        dialog = opened()
        field = lambda name: dialog.locator(
            f".mb-dialog-field:has([data-role='{name}'])")
        note = dialog.locator("[data-role='note']")
        # THERMAL FIRST, its box at the record's temperature, said in the
        # mode's state's words (`engines/vibration-frames.md` § 2), the
        # note's first word capitalised.
        expect(field("temperature")).to_be_visible()
        expect(field("quanta")).to_be_hidden()
        expect(note).to_contain_text("Thermal at ", timeout=60000)
        # WHAT THE STRAIGHT LINE DOES TO EACH BOND, the load door's line for
        # the rule chosen (`engines/vibration-frames.md` § 4.1).
        expect(note).to_contain_text("The straight-line move of mode 1 ")
        # n QUANTA: its number, no temperature; the note follows it; a
        # number that is none said in the doors' words, in the note, and
        # Next held on it (`web/spectra.md` § 4.3; the user, 2026-12-02:
        # "Server decides").
        dialog.locator("[data-role='state']").select_option("quanta")
        expect(field("quanta")).to_be_visible()
        expect(field("temperature")).to_be_hidden()
        # ITS BOX NAMED BY ITS LABEL as the dialog shows it (§ 4.3, § 3.3:
        # a sentence that names a box names it by its label on the page).
        dialog.locator("[data-role='quanta']").fill("2.5")
        label = field("quanta").locator("span").first.inner_text()
        refused = (f"the {label} box is a whole number, 0 or more; 2.5 is "
                   f"not one")
        expect(note).to_have_text(refused, timeout=60000)
        dialog.locator("[data-action='confirm']").click()
        expect(dialog.locator("[data-role='error']")).to_have_text(refused)
        dialog.locator("[data-role='quanta']").fill("2")
        expect(note).to_contain_text("2 quanta exactly", timeout=60000)
        # ONE QUANTUM, its noun singular.
        dialog.locator("[data-role='quanta']").fill("1")
        expect(note).to_contain_text("holds 1 quantum on average",
                                     timeout=60000)
        # TEN QUANTA, 2 eV: said in the note; the note shorter at two
        # quanta lifts nothing -- the dialog's top and its Next stay where
        # they were.
        dialog.locator("[data-role='quanta']").fill("10")
        expect(note).to_contain_text("may no longer hold", timeout=60000)
        next_button = dialog.locator("[data-action='confirm']")
        before = (dialog.bounding_box()["y"], next_button.bounding_box()["y"])
        dialog.locator("[data-role='quanta']").fill("2")
        expect(note).to_contain_text("2 quanta exactly", timeout=60000)
        assert (dialog.bounding_box()["y"],
                next_button.bounding_box()["y"]) == before
        # ASKED TO CONFIRM; No writes nothing.
        dialog.locator("[data-role='quanta']").fill("10")
        expect(note).to_contain_text("may no longer hold", timeout=60000)
        next_button.click()
        modal = page.locator("dialog.molbuilder-warning-modal")
        expect(modal).to_contain_text("holds many quanta")
        modal.locator("[data-action='cancel']").click()
        expect(page.locator("#frameset-status")).to_have_text("not written")
        # TWO QUANTA, written -- the folder announced as every subscriber
        # compares it, its absolute path (`web/projects.md` § 2).
        # A FUNCTION, so Playwright runs its body whole (a string of two
        # statements left the listener unattached).
        page.evaluate("() => { window.__announced = []; "
                      "window.molbuilder.projects.onFolderChanged("
                      "  (e) => window.__announced.push(e.dir)); }")
        dialog = opened()
        dialog.locator("[data-role='state']").select_option("quanta")
        dialog.locator("[data-role='quanta']").fill("2")
        expect(dialog.locator("[data-role='note']")).to_contain_text(
            "2 quanta exactly", timeout=60000)
        dialog.locator("[data-action='confirm']").click()
        where_and_name_answered(page, project, project / "structure", "q2")
        expect(page.locator("#frameset-status")).to_contain_text(
            "frame 1 of 3:", timeout=60000)
        # THE BOND CHECK'S NUMBERS, in the words the command line prints.
        expect(page.locator("#frameset-status")).to_contain_text(
            "The straight-line move of mode 1 ")
        assert str(project / "structure") in page.evaluate(
            "window.__announced"), page.evaluate("window.__announced")
    rows = read(StructureCodec().load(project / "structure" / "q2.xyz",
                                      frames=True))
    assert rows.value("quanta") == 2
    assert rows.value("temperature_k") is None
    assert rows.value("mode_index_1based") == 1
    assert not (project / "structure" / "mode1.xyz").exists()


# --------------------------------------------------------------------- #
#  The data file, of a run's own                                         #
# --------------------------------------------------------------------- #


def test_the_element_is_the_atoms_element_never_its_species_label(
        real_water_linear):
    """`/structure/element` says *the chemical symbol* (`model/chemistry.md`
    § 3: a species is a label and an element): the run's hydrogens are labelled
    `H1` and `H2`, the file states `H` there, the labels kept in the structure
    the group holds whole.  THE SILENT FAILURE: the variable was filled from the
    labels, so a reader selecting gold by element missed every labelled gold
    atom.  And the group is the one layout every data file shares
    (`model/datafiles.md` § 3a): each cell vector's periodicity over
    `cell_vector` -- a script reading it by lattice vector never handed a
    Cartesian axis."""
    import xarray as xr
    nc = _data_file(_final(real_water_linear))
    group = xr.load_dataset(nc, group="structure")
    assert [str(e) for e in group.element.values] == ["O", "H", "H"]
    back = Structure.from_dict(read_spectra_data(nc)["structure"])
    assert back.elements == ["O", "H1", "H2"]
    assert group.axis_kind.dims == ("cell_vector",), group.axis_kind.dims
    assert list(group.axis_kind.values) == list(back.axis_kind)


def test_every_axis_is_a_coordinate_a_reader_selects_by(real_water_probed):
    """`model/datafiles.md` § 2a: every axis a coordinate of its own name, so a
    reader selects by value -- a temperature of the thermochemistry's grid, a
    mode, an atom.  THE SILENT FAILURE (the 2026-10-23 review): the file's axes
    carried their values under other names (`index_1based`, `temperatures_K`),
    so `.sel(temperature_k=298.15)` raised and xarray indexed no axis of any
    group.

    MUTATION THIS MUST FAIL AGAINST: an axis's values named other than the
    axis."""
    import xarray as xr
    final = _final(real_water_probed)
    d = _read(final)
    nc = _data_file(final)
    for group in ("structure", "equilibrium", "modes",
                  "modes/electronic_structure", "thermo/grid"):
        ds = xr.load_dataset(nc, group=group)
        assert set(ds.sizes) <= set(ds.indexes), (group, dict(ds.sizes),
                                                  list(ds.indexes))
    th = d["thermo"]
    grid = xr.load_dataset(nc, group="thermo/grid")
    assert float(grid.g_eh.sel(temperature_k=th["temperature_K"])) == th["g_eh"]
    modes = xr.load_dataset(nc, group="modes")
    assert float(modes.frequency_cm1.sel(mode=2)) == \
        d["modes"][1]["frequency_cm1"]
    # EVERY NAME THE FILE GIVES OTHERWISE THAN THE RESULT KEYS IT, as the
    # catalogue states it (`model/datafiles.md` § 9.2), the result's value
    # beside it.  THE SILENT FAILURE: a writer still naming them by the
    # result's keys -- a script reading by the catalogue finds nothing.
    eq = xr.load_dataset(nc, group="equilibrium")
    assert float(eq.total_energy_eh) == d["equilibrium"]["scf_energy_eh"]
    assert int(eq.attrs["homo_index"]) == d["equilibrium"]["homo_idx"]
    assert np.array_equal(
        modes.eigenvector_canonical_per_amu12.sel(mode=2).values,
        np.asarray(d["modes"][1]["eigenvector_canonical"]))
    thermo = xr.load_dataset(nc, group="thermo")
    assert float(thermo.temperature_k) == th["temperature_K"]
    assert float(thermo.s_eh_per_k) == th["s_eh_k"]
    probe = xr.load_dataset(nc, group="modes/electronic_structure")
    probed = next(m for m in d["modes"] if m["electronic_structure"])
    es = probed["electronic_structure"]
    row = probe.sel(probed_mode=probed["index_1based"])
    assert float(row.total_energy_eh.sel(node=0)) == es["scf_energies_eh"][0]
    assert np.array_equal(row.mo_energy_eh.sel(node=1).values,
                          es["mo_energies_eh"][1])
    assert np.array_equal(row.q_amu12_ang.values, es["q_amu12_ang"])
    for k, m in enumerate(d["modes"]):
        for name, key in (("ir_intensity_km_per_mol", "ir_intensity_km_mol"),
                          ("raman_activity_ang4_per_amu",
                           "raman_activity_a4_amu")):
            np.testing.assert_array_equal(
                np.asarray(modes[name].values[k], dtype=float),
                np.asarray(np.nan if m[key] is None else m[key],
                           dtype=float))
