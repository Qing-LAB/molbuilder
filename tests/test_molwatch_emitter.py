"""Unit tests for molbuilder.trajectory_log.emitter.MolwatchEmitter.

The class is the source-of-truth for the streaming ``<JOB>.molwatch.log``
emitter, and the PySCF script imports it (from ``mb_pyscf.pyz``).

These tests write through the class with the suite's one PySCF molecule
stand-in (`support.pyscf_mol`) and a hand-built ``envs`` dict, and read the
log back through the registered reader (`molbuilder.parse`), so what the
writer says is what molwatch reads -- without needing PySCF.

WHY ITS INPUT IS TYPED, NOT RUN: the writer's inputs are what PySCF hands
it -- a ``mol`` and geomeTRIC's callback values -- and PySCF lives only in
the ``molbuilder-pySCF`` env, never in the suite's.  The values here are
chosen so each converted number is known by hand: a gradient of -0.05
Ha/Bohr is a force of +0.05 x 51.42 eV/Ang, the sign and the unit the
science rule pins (`process/testing.md` § 3b, the scientific exception).
No run makes a number whose conversion a test knows in advance; the log a
real PySCF run writes through this class is read end to end by
`test_pyscf_relaxation_outcome_e2e.py` (the run, `support.real_runs`).

This file pins what the reader reads back from the writer's lines -- for
the SCF table, by the one table both take their order from
(`trajectory_log.keys.SCF_TABLE`)."""

from __future__ import annotations

import numpy as np
import pytest

from molbuilder.constants import HARTREE_BOHR_EV_ANGSTROM_ASE, HARTREE_EV
from molbuilder.pyscf.input import CREATED_BY
from molbuilder.trajectory_log import MolwatchEmitter
from support.pyscf_mol import PySCFMolecule


@pytest.fixture
def h2_mol():
    return PySCFMolecule(["H", "H"], [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])


def _read(path):
    """The log as the registered reader reads it (`molbuilder.parse`)."""
    from molbuilder.parse import parse
    return parse(str(path))


def test_the_preview_and_a_clean_step_read_back_as_written(tmp_path, h2_mol):
    """The constructor writes the header -- the engine and the writer the
    deck told it (`engines/pyscf.md` § 4) -- and the step-0 preview, before
    any SCF would run, so molwatch can render the structure the moment a
    person loads the file: read back, the preview is the molecule as given,
    no energy, no force, an empty SCF table.  A clean step after it -- no
    force, no SCF history -- reads back with its energy and its largest
    force 0.  The writer's name no reader reads: its line is the fact."""
    p = tmp_path / "h2.molwatch.log"
    em = MolwatchEmitter(str(p), "h2", h2_mol, engine="pyscf",
                         generator=CREATED_BY)
    read = _read(p)
    assert read.source_format == "pyscf"
    assert f"# generator: {CREATED_BY}" in p.read_text()
    (preview,) = read.frames
    assert preview.preview and preview.step_index == 0
    assert list(preview.structure.elements) == ["H", "H"]
    np.testing.assert_allclose(preview.structure.positions,
                               [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    assert preview.energy is None and preview.max_force is None
    assert preview.scf_history == []

    em.opt_step_hook({"mol": h2_mol, "energy": 0.0,
                      "gradients": np.zeros((2, 3))})
    step = _read(p).frames[1]
    assert step.step_index == 1 and not step.preview
    assert step.energy == 0.0 and step.max_force == 0.0
    np.testing.assert_array_equal(step.forces, np.zeros((2, 3)))
    assert step.scf_history == []


def test_a_new_scf_run_starts_the_step_s_table_again(tmp_path, h2_mol):
    """Each SCF cycle is buffered and the next step's table holds them;
    cycle 0 is a new SCF run starting, so the cycles before it are not that
    step's.  A callback with no cycle number, or none of its energy, is
    geomeTRIC's before the SCF has one -- nothing is added (one example
    each: the emitter has one rule for it)."""
    p = tmp_path / "h2.molwatch.log"
    em = MolwatchEmitter(str(p), "h2", h2_mol, engine="pyscf",
                         generator=CREATED_BY)
    em.scf_cycle_hook({"cycle": 0, "e_tot": -1.10, "last_hf_e": None,
                       "norm_gorb": 1.0e-2, "norm_ddm": 1.0e-3})
    em.scf_cycle_hook({"cycle": 1, "e_tot": -1.15, "last_hf_e": -1.10,
                       "norm_gorb": 1.0e-4, "norm_ddm": 1.0e-5})
    em.scf_cycle_hook({"cycle": 0, "e_tot": -1.16, "last_hf_e": None,
                       "norm_gorb": 5.0e-3, "norm_ddm": 5.0e-4})
    em.scf_cycle_hook({"e_tot": -1.16})
    em.scf_cycle_hook({"cycle": 1})
    em.opt_step_hook({"mol": h2_mol, "energy": -1.16,
                      "gradients": np.zeros((2, 3))})
    (row,) = _read(p).frames[1].scf_history
    assert row["cycle"] == 1
    assert row["energy"] == pytest.approx(-1.16 * HARTREE_EV)


def test_a_step_reads_back_its_energy_and_forces_in_ev(tmp_path, h2_mol):
    """SCIENCE (`process/testing.md` § 3b): a step's energy in eV (Hartree x
    27.211...), and its forces the gradient's opposite in eV/Å -- a
    gradient of -0.05 Ha/Bohr on the first H is a force of +0.05 x 51.42
    eV/Å, the largest force that size -- with the SCF cycles buffered
    before it as its table."""
    p = tmp_path / "h2.molwatch.log"
    em = MolwatchEmitter(str(p), "h2", h2_mol, engine="pyscf",
                         generator=CREATED_BY)
    em.scf_cycle_hook({"cycle": 0, "e_tot": -1.15, "last_hf_e": -1.10,
                       "norm_gorb": 1.0e-4, "norm_ddm": 1.0e-5})
    # As pyscf.geomopt.geometric_solver hands it: the gradient in Ha/Bohr,
    # under geomeTRIC's plural key.
    em.opt_step_hook({"mol": h2_mol, "energy": -1.15,
                      "gradients": np.array([[-0.05, 0.0, 0.0],
                                             [+0.05, 0.0, 0.0]])})
    step = _read(p).frames[1]
    force = 0.05 * HARTREE_BOHR_EV_ANGSTROM_ASE
    assert step.energy == pytest.approx(-1.15 * HARTREE_EV)
    np.testing.assert_allclose(step.forces, [[force, 0.0, 0.0],
                                             [-force, 0.0, 0.0]], atol=1e-8)
    assert step.max_force == pytest.approx(force)
    assert len(step.scf_history) == 1


def test_a_step_callback_before_its_gradients_writes_nothing(tmp_path,
                                                            h2_mol):
    """A geomeTRIC callback that fires before mol/energy/gradients are
    populated is a no-op -- the emitter must not crash and must not
    write a stale block.  One example, as the emitter has one rule for
    it: the gradients not yet there."""
    p = tmp_path / "h2.molwatch.log"
    em = MolwatchEmitter(str(p), "h2", h2_mol, engine="pyscf",
                         generator=CREATED_BY)
    before = p.read_text()
    em.opt_step_hook({"mol": h2_mol, "energy": -1.0})
    assert p.read_text() == before, "no-op envs must not write to the log"
    assert len(_read(p).frames) == 1     # the preview alone


def test_each_scf_value_is_read_back_from_the_column_it_was_written_in(
        tmp_path, h2_mol):
    """`engines/pyscf.md` § 4: the SCF table's columns are one table, in the
    order its rows write them (`trajectory_log.keys.SCF_TABLE`), which the
    writer renders and the reader reads by -- so each cycle's energy, its
    change, the orbital gradient's norm, the density's change and the clock
    come back from the registered reader as the deck wrote them: a norm the
    deck did not have read as none, and the first cycle's change 0, the
    change from no energy before it as the columns' declaration states it
    (`molwatch_grammar.SCF_COLUMNS`).  THE SILENT FAILURE: a column inserted
    in the writer alone, and the reader taking the density's change for the
    gradient's norm, with no error."""
    import time
    p = tmp_path / "h2.molwatch.log"
    em = MolwatchEmitter(str(p), "h2", h2_mol, engine="pyscf",
                         generator=CREATED_BY)
    before = time.time()
    em.scf_cycle_hook({"cycle": 0, "e_tot": -1.10, "last_hf_e": None,
                       "norm_gorb": 1.0e-2, "norm_ddm": 1.0e-3})
    em.scf_cycle_hook({"cycle": 1, "e_tot": -1.15, "last_hf_e": -1.10,
                       "norm_gorb": None, "norm_ddm": 1.0e-5})
    after = time.time()
    em.opt_step_hook({"mol": h2_mol, "energy": -1.15,
                      "gradients": np.zeros((2, 3))})
    rows = _read(p).frames[1].scf_history
    assert [(r["cycle"], r["energy"], r["delta_E"], r["gnorm"], r["ddm"])
            for r in rows] == [
        (1, pytest.approx(-1.10 * HARTREE_EV), 0.0,
         pytest.approx(1.0e-2 * HARTREE_EV), pytest.approx(1.0e-3)),
        (2, pytest.approx(-1.15 * HARTREE_EV),
         pytest.approx(-0.05 * HARTREE_EV), None, pytest.approx(1.0e-5)),
    ], rows
    assert all(before - 1e-3 <= r["wall_clock_s"] <= after + 1e-3
               for r in rows), rows
