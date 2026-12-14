"""The PySCF vibration's E2E (`engines/vibration.md` § 4, its test map § 10).

Water, on this workstation, through the WHOLE framework loop:
``describe --calculation vibration`` → ``prep task`` →
``launch --mode direct`` → a ``.spectra.json`` in the run's folder, every
phase complete, loadable through the Results door.  Two runs of free water:
one asking Raman and not infrared (:func:`water`), and the default --
infrared alone, independent of Raman -- whose intensities are held to
water's literature windows at B3LYP/def2-SVP: the band-level validation of
the infrared (`engines/vibration.md` § 4.6; a mode-by-mode comparison with
another program is not done).

Needs the ``molbuilder-pySCF`` env on this machine; skipped cleanly
anywhere else.  Wall cost ~1 min total (water is 17 s a run); a run
another module reads too is made once, in `support.real_runs` (:func:`water`,
``real_water_held``, ``real_water_probed``).
"""
from __future__ import annotations

import json
import subprocess

import re

import numpy as np
import pytest

from _road import env_bin
from support.real_runs import makes_a_real_run, water_vibration
from support.tooling import GPU, needs
from molbuilder.structure import FROZEN_LABEL


def _in_the_env(script) -> "subprocess.CompletedProcess":
    """``script`` run by the PySCF env's own python, by its path -- what runs
    in an env is the env's own (`ops/installation.md` M6), never a bare
    ``python`` an activation was trusted to put first."""
    return subprocess.run([str(env_bin("molbuilder-pySCF") / "python"),
                           str(script)],
                          capture_output=True, text=True, timeout=1800)


def _bundle_head(folder, *objects) -> str:
    """A probe's first lines, the way a PySCF script starts
    (`engines/pyscf.md` § 3): ``mb_pyscf.pyz`` written into ``folder``, then
    its run settings, its own head and an import of each of ``objects`` from the
    bundle, bound as ``_mb_<its name>`` -- so a probe runs the code a run
    executes, under the env that runs it, where molbuilder is not
    installed.  It is started as a run script starts a deck."""
    from molbuilder.config.pyscf import PySCFConfig
    from molbuilder.pyscf.input import (emit_bundle_imports,
                                        emit_run_settings_block,
                                        emit_script_head)
    from molbuilder.runfiles import PYSCF_BUNDLE
    from molbuilder.runwrap import build
    (folder / PYSCF_BUNDLE).write_bytes(build(PYSCF_BUNDLE))
    return "\n".join([*emit_run_settings_block(PySCFConfig()),
                      *emit_script_head(),
                      *emit_bundle_imports(*objects)])


def _as_written(run):
    """A shared run's result, as the run wrote it."""
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    return json.loads(
        on_label_at(run.attempt("freq"), ROLE_SPECTRA).read_text())


@pytest.fixture(scope="module")
def water(real_water_vibration):
    """Free water's vibration, Raman asked and infrared not, a converged SCF
    asked to be told (`support.real_runs.water`): its result."""
    return _as_written(real_water_vibration)


def test_a_result_whose_run_asked_no_infrared_says_so_at_the_one_door(
        water, real_water_vibration, web_client, monkeypatch):
    """`engines/vibration.md` § 3.1, `web/spectra.md` § 3.2: a result whose
    run had Compute IR off carries no infrared, and the one door every
    reader asks (`spectra.infrared.infrared_view_of`, through
    `postprocess.infrared_view` and the load route alike) refuses it by
    name, in the result's own facts -- "Compute IR intensities was off" -- from the
    result, the run's folder or the result's data file alike.  The water
    run above asked Raman and not infrared.  THE SILENT FAILURE: the
    refusal blaming the charges the run never printed, or a route of its
    own answering differently from the script's door.  MUTATION THIS MUST
    FAIL AGAINST: `no_charges_reason` not asking whether the run asked
    (`infrared.asked`)."""
    from molbuilder.postprocess import infrared_view
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.spectra.infrared import InfraredError
    from support.pages import spectra_served
    d = water
    assert d["phase_ir"] == "not requested"
    path = on_label_at(real_water_vibration.attempt("freq"), ROLE_SPECTRA)
    # ...FROM EACH FORM A VIBRATION IS READ FROM: the result, the run's
    # folder, the result's data file (`vibration_frames.result_file_of`).
    from molbuilder.runfiles import ROLE_SPECTRA_DATA
    attempt = real_water_vibration.attempt("freq")
    for form in (path, attempt, on_label_at(attempt, ROLE_SPECTRA_DATA)):
        with pytest.raises(InfraredError) as e:
            infrared_view(form)
        assert "Compute IR intensities was off" in str(e.value), (form, str(e.value))
    # ...and the load route: the result loads, its infrared said absent in
    # the same words, no view (`web/spectra.md` § 3.2).
    got = spectra_served(web_client, monkeypatch, path,
                         infrared={"direction": "z"})
    assert "Compute IR intensities was off" in got.get("infrared_absent", ""), got
    assert "infrared" not in got, sorted(got)
    # ...and whether it was asked, read once for every surface of the page
    # (`infrared.asked`, `web/spectra.md` § 3): not.
    assert got["infrared_asked"] is False, got


def test_water_runs_the_whole_loop_and_the_viewer_can_load_it(
        water, real_water_vibration):
    """The plain water run end to end, read back as its readers read it:
    each phase it asked complete and each it did not `not requested`
    (`engines/vibration.md` § 4.9); the relaxation converged and the file's
    geometry the RELAXED one the Hessian was taken at (§ 4.2); water's three
    frequencies in their windows; full RRHO thermochemistry whose headline
    is a row of its grid (§ 4.7); the monitor beside the run reading it with
    the framework's readers and judging a CPU run on no GPU
    (`execution/run-reports.md` § 2.1a, § 2.3, § 2.5); and the result loading
    through the Results door, every atom's mass stated (§ 6.2, § 6.6).

    THE SILENT FAILURE: a result that loads and draws while its geometry is
    the input's, its headline thermochemistry a different sum from its
    curves, or its monitor judging a GPU a CPU run never held."""
    d = water

    from molbuilder.spectra.results import SCHEMA_VERSION
    assert d["schema_version"] == SCHEMA_VERSION
    for k in ("phase_relaxation", "phase_frequencies", "phase_raman"):
        assert d[k] == "complete", (k, d[k])
    # the probe was never asked for (`es_mode_selection` left at `skip`):
    # the flag says so from the first write (vibration.md § 4.9) -- and so
    # does infrared's, which this description does not ask for either
    assert d["phase_es"] == "not requested"
    assert d["config"]["compute_ir"] is False
    assert d["phase_ir"] == "not requested"

    # D3, live: the relaxation ran, was tracked, and converged.
    rel = d["relaxation"]
    assert rel["enabled"] and rel["converged"] and rel["n_steps"] >= 1
    # ONE SHAPE ON BOTH ENGINES (`engines/vibration.md` § 6.2, the result's
    # `relaxation` row): every key stated, `record` null where no call of
    # its own relaxed -- PySCF relaxes inside its one deck.
    assert set(rel) == {"enabled", "already_relaxed", "n_steps", "record",
                        "max_force_eh_bohr", "max_force_all_atoms_eh_bohr",
                        "converged", "warning"}, sorted(rel)
    assert rel["record"] is None and rel["already_relaxed"] is False, rel
    assert rel["max_force_eh_bohr"] < 1e-3
    # THE SAME OVER EVERY ATOM, beside the judged one, from the relaxation's
    # own steps (§ 4.3, § 6.2; `results.judged_force`): nothing held here,
    # so the two are one number.  THE SILENT FAILURE: the key stated null
    # on every PySCF relaxation (2.94.1's deck stored the judged one alone).
    assert rel["max_force_all_atoms_eh_bohr"] is not None, rel
    assert rel["max_force_all_atoms_eh_bohr"] == rel["max_force_eh_bohr"], rel
    # The geometry in the file is the one the Hessian was taken at -- the
    # RELAXED one, not the input (§ 4.2): the relaxation moved
    # atoms, so the two must differ.
    from support.road import WATER as ROAD_WATER, road_structure
    _moved = np.abs(np.asarray(d["structure"]["positions"])
                    - road_structure(ROAD_WATER).positions).max()
    assert _moved > 1e-4, f"the structure is still the input geometry ({_moved})"

    # Water's three modes at B3LYP/def2-SVP (harmonic): bend ~1639,
    # stretches ~3791/3886.  Windows generous enough for BLAS-level
    # variation, tight enough that a broken Hessian cannot pass.
    freqs = sorted(m["frequency_cm1"] for m in d["modes"])
    assert len(freqs) == 3
    assert 1550 < freqs[0] < 1750
    assert 3600 < freqs[1] < 3950
    assert 3700 < freqs[2] < 4050

    # D2 + the plots' data: the thermo block, full RRHO for a free
    # molecule, ZPE ~13.3 kcal/mol (water's known value), the T grid.
    th = d["thermo"]
    assert th["regime"] == "rrho"
    assert 0.019 < th["zpe_eh"] < 0.023
    assert th["g_eh"] < d["equilibrium"]["scf_energy_eh"] + 0.05
    # ONE quantity under one label (§ 4.7): the headline T is on
    # the grid and the grid's row there IS the headline -- full RRHO both.
    tg = th["grid"]["temperatures_K"]
    assert len(tg) == 31 and th["temperature_K"] in tg
    k = tg.index(th["temperature_K"])
    assert th["g_eh"] == th["grid"]["g_eh"][k]
    assert th["s_eh_k"] == th["grid"]["s_eh_k"][k]
    assert "the headline and the grid alike" in th["note"]

    # THE MONITOR BESIDE IT read the run with the framework's readers
    # (`run-reports.md` § 2.3): how it ended in the Results tab's words,
    # the progress log's last step -- and the JOB's basis, a run started
    # directly being its process tree, a CPU run judged on no GPU (§ 2.1a).
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at, run_of
    attempt = real_water_vibration.attempt("freq")
    log = run_of(attempt).file(".monitor.log").read_text()
    closing = [ln for ln in log.splitlines() if "[STATUS]" in ln][-1]
    assert "finished" in closing and "| step " in closing, closing
    # the force beside the stage's own tolerance, from the header the deck
    # wrote over prep's seed -- read afresh, not from the seed's old offset
    assert "max force" in closing and "(tol 0.0102" in closing, closing
    # PySCF's own SCF, as its progress log states it: the last cycle and
    # its residuals (`molwatch_reader.MolwatchReader.now`)
    assert "SCF iteration" in closing and "dE " in closing, closing
    # ...each beside its criterion, which the deck read back off its own
    # solver, in eV (`molwatch_grammar.scf_criteria`, web/trajectory.md § 3)
    import re
    assert re.search(r"dE \S+ eV \(tol \S+\)", closing), closing
    assert re.search(r"\|g\| \S+ eV \(tol \S+\)", closing), closing
    # every finished step is a converged SCF -- the first one too: a PySCF
    # block is written when its step ENDS
    said = [ln for ln in log.splitlines() if "[NOTIFY]" in ln]
    assert any("scf_converged" in ln for ln in said), said
    basis = next(ln for ln in log.splitlines() if "[UTIL-BASIS]" in ln)
    assert ("[launched on]" in basis and "cpu time [process tree]" in basis
            and "mem [process tree" in basis), basis
    summary = next(ln for ln in log.splitlines() if "[UTIL-SUMMARY]" in ln)
    assert "gpu" not in summary.lower(), summary
    import re
    mean = float(re.search(r"cpu mean=(\d+)%", summary).group(1))
    assert 0.0 < mean <= 120.0, summary

    # The Results door loads it -- the tab's half of the bar.
    from molbuilder.sidecars.spectra import parse_spectra_json
    r = parse_spectra_json(str(on_label_at(attempt, ROLE_SPECTRA)))
    assert r.engine == "pyscf" and len(r.modes) == 3

    # THE RESULT STATES EVERY ATOM'S MASS -- `chemistry.atomic_mass`'s, the
    # table the deck's masses are stated from (I3) -- and each mode's derived
    # values beside it, which the reader above took and checked
    # (`engines/vibration.md` § 6.2, § 6.6).
    from molbuilder.chemistry import atomic_mass
    from molbuilder.spectra.derived import DERIVED_MODE_KEYS
    eq = d["equilibrium"]
    # The elements are the structure's (schema 9, § 6.10, part 1); the masses
    # stay beside the geometry's energies, every atom's.
    assert eq["masses_amu"] == [atomic_mass(e)
                                for e in d["structure"]["elements"]], eq
    for m in d["modes"]:
        assert all(k in m for k in DERIVED_MODE_KEYS), sorted(m)
    # FROM v15 the modes' thermal block too, at the record's temperature
    # among the modes' own (§ 6.11, part 3).
    assert d["thermo"]["temperature_K"] in d["modes_thermal"]["temperature_k"]
    assert len(d["modes_thermal"]["mean_quanta"]) == len(d["modes"])


def test_modes_are_matched_by_their_mass_weighted_shape_not_their_rank(
        real_water_vibration):
    """A displacement sweep's question that needs modes over atoms of
    UNEQUAL mass (`engines/vibration.md` § 5.9): which mode of one stage is
    which mode of another.  Free water from the road -- three modes over an
    oxygen and two hydrogens; the SIESTA road's sweep runs CO2 with its
    carbon held, whose two free atoms are oxygens of one mass, so it cannot
    show the weighting.  A pure function asked of the real modes, changed in
    memory -- no record is written.  Two things a second stage can do to
    the reference's modes, and the answer each must get:

    * **swap rank** -- the same motions listed in another order: each
      reference mode finds its own motion, overlap 1;
    * **mix** -- two modes turned into each other by an angle θ in the
      mass-weighted space, ``L' = cos θ L_a + sin θ L_b``: each still finds
      the mode it mostly is, and the overlap is the mass-weighted cosine,
      ``cos θ``, exactly.

    MUTATIONS THIS MUST FAIL AGAINST: matching by rank (the swap is missed);
    the overlap without the √m weighting -- the canonical vectors are
    orthonormal only in the mass-weighted metric, so over an oxygen and two
    hydrogens the unweighted cosine is not ``cos θ``."""
    import math
    from dataclasses import replace

    from molbuilder.chemistry import atomic_mass
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.spectra.displacement_sweep import match_modes
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    ref = parse_spectra_json(str(on_label_at(
        real_water_vibration.attempt("freq"), ROLE_SPECTRA)))
    m = ref.modes
    masses = [atomic_mass(ref.equilibrium_elements[i])
              for i in ref.free_atom_idxs]
    assert len(m) == 3 and len(set(masses)) == 2, (len(m), masses)

    swapped = replace(ref, modes=[m[0], m[2], m[1]])
    index, overlap = match_modes(ref, swapped, masses)
    assert index == [0, 2, 1], index
    assert overlap == pytest.approx([1.0, 1.0, 1.0], abs=1e-9)

    theta = math.radians(30.0)
    la = np.asarray(m[0].eigenvector_canonical, float)
    lb = np.asarray(m[1].eigenvector_canonical, float)
    mixed = replace(ref, modes=[
        replace(m[0], eigenvector_canonical=math.cos(theta) * la
                + math.sin(theta) * lb),
        replace(m[1], eigenvector_canonical=-math.sin(theta) * la
                + math.cos(theta) * lb),
        m[2]])
    index, overlap = match_modes(ref, mixed, masses)
    assert index == [0, 1, 2], index
    assert overlap[0] == pytest.approx(math.cos(theta), abs=1e-9)
    assert overlap[1] == pytest.approx(math.cos(theta), abs=1e-9)
    assert overlap[2] == pytest.approx(1.0, abs=1e-9)


def test_ir_alone_runs_decoupled_and_lands_in_waters_windows(real_water_probed):
    """IR without Raman (`engines/vibration.md` § 4.6): the intensities in
    water's literature windows at B3LYP/def2-SVP -- bend strongest
    (~55 km/mol), asym stretch middle (~27), sym stretch weakest (~5).  This
    is the band-level validation of the infrared; the windows are wide
    enough for method/BLAS wiggle and narrow enough that a wrong prefactor
    (off by any structural factor) cannot pass."""
    # The defaults: infrared on, Raman off (`engines/vibration.md` § 3.1).
    d = _as_written(real_water_probed)
    modes = sorted(d["modes"], key=lambda m: m["frequency_cm1"])
    ir = [m["ir_intensity_km_mol"] for m in modes]
    assert all(v is not None for v in ir), "IR-only must fill every mode"
    bend, sym, asym = ir
    assert 30.0 < bend < 90.0, f"bend {bend} outside water's window"
    assert 0.5 < sym < 15.0, f"sym stretch {sym} outside water's window"
    assert 10.0 < asym < 60.0, f"asym stretch {asym} outside water's window"
    assert bend > asym > sym, "water's IR ordering is bend > asym > sym"
    # WHICH ROUTE produced dmu/dR is recorded, because the two cost
    # wildly different amounts and a reader looking at a slow run
    # deserves to know which one they got.  Without this assertion the
    # test passes identically whether the analytic path fired or
    # silently never did -- and "silently never did" is a 6N-SCF
    # regression that looks like success.
    # § 4.6: analytic when infrared alone is asked and no atom is held --
    # here -- wherever the env holds `pyscf.prop.infrared`; the env's fact
    # read from the env itself, never from the deck.
    analytic = subprocess.run(
        [str(env_bin("molbuilder-pySCF") / "python"), "-c",
         "import pyscf.prop.infrared"], capture_output=True).returncode == 0
    assert d["ir_route"] == ("analytic" if analytic
                             else "finite-difference"), (d["ir_route"],
                                                         analytic)
    # THE VECTOR IS THE ONE THE INTENSITY CAME FROM (`engines/vibration.md`
    # § 4.6, schema 12): every direction's strength is read from it, so a
    # vector kept in another unit or another projection would put every
    # held molecule's column wrong while the file's own column stayed right.
    from molbuilder.constants import IR_KM_MOL_PER_D2_A2_AMU
    for m in modes:
        v = m["dipole_derivative_d_per_ang_amu12"]
        assert v is not None and len(v) == 3, m
        assert IR_KM_MOL_PER_D2_A2_AMU * sum(x * x for x in v) == \
            pytest.approx(m["ir_intensity_km_mol"], rel=1e-9), m

    # Raman was NOT requested: its phase says so (vibration.md § 4.9),
    # and the run says so as a route, not as a zero.  Infrared's own flag
    # is closed by the dipole sweep -- the one a reader waits on while that
    # sweep, which writes nothing until it ends, runs (§ 4.9).
    assert d["phase_ir"] == "complete"
    assert d["phase_raman"] == "not requested"
    assert all(m["raman_activity_a4_amu"] in (None, 0.0) for m in modes)
    assert d["raman_route"] == "none" and d["raman_fd_step_ang"] is None


@makes_a_real_run("module", "molbuilder-pySCF")
def solvated(tmp_path_factory):
    """Water in water, by the one maker of a water vibration
    (`support.real_runs.water_vibration`): water as the solvent, and IR OFF
    (it defaults on) -- Raman stays off, its default: the one route PCM
    reaches (`engines/vibration.md` § 4.6)."""
    return water_vibration(tmp_path_factory, "solvated",
                           settings={"solvent": "water", "compute_ir": False})


def test_water_in_water_runs_the_solvated_chain_end_to_end(solvated, water):
    """The solvated run on the route PCM reaches (`engines/vibration.md`
    § 4.6, its PCM box): PCM water, the relaxation
    and the Hessian under one solvated Hamiltonian -- PySCF's analytic
    Hessian adds the solvent's own response (`with_solvent.hess`).  IR and
    Raman are OFF: their routes are built without that term.  The physics
    pins are deliberately loose: PCM shifts water's bands by tens of
    cm^-1, so the gas windows widen; what is being proven is the solvated
    run completing with real numbers, and the solvent applied.  The
    frequencies' windows hold gas water's too, so what only the applied
    solvent changes is read from the two results: the solvated run's
    enthalpy below the gas run's (:func:`water`, the same method) by more
    than 3 mEh (2 kcal/mol) -- the continuum's stabilisation of water is
    several kcal/mol (measured 2.67.11: 9.4 mEh, the regime RRHO in both).

    THE SILENT FAILURE: a solvated deck that never applies its solvent --
    the solvent named in its text, the run gas water."""
    d = _as_written(solvated)

    assert d["phase_relaxation"] == "complete"
    assert d["phase_frequencies"] == "complete"
    modes = sorted(d["modes"], key=lambda m: m["frequency_cm1"])
    freqs = [m["frequency_cm1"] for m in modes]
    assert 1500.0 < freqs[0] < 1800.0, f"solvated bend {freqs[0]}"
    assert 3400.0 < freqs[1] < 4100.0 and 3400.0 < freqs[2] < 4100.0, freqs
    assert all(m["raman_activity_a4_amu"] is None for m in modes)
    assert all(m["ir_intensity_km_mol"] is None for m in modes)
    assert d["thermo"]["grid"]["temperatures_K"], "thermo grid missing"
    assert d["raman_route"] == "none"
    gas = water
    assert d["thermo"]["regime"] == gas["thermo"]["regime"], (
        d["thermo"]["regime"], gas["thermo"]["regime"])
    assert d["thermo"]["h_eh"] < gas["thermo"]["h_eh"] - 3e-3, (
        d["thermo"]["h_eh"], gas["thermo"]["h_eh"])


@pytest.mark.engine
@needs("molbuilder-pySCF")
def test_asking_for_ir_does_not_move_the_frequencies(tmp_path):
    """The analytic route must return the Hessian the NO-IR path returns
    (`engines/vibration.md` § 4.6: *"Asking for intensities must not move
    the frequencies"*).

    ``pyscf.prop.infrared`` computes a Hessian on its way to dmu/dR, and
    two of its choices differ from ``Hessian.kernel()``:

      * ``proc_hessian_`` is ``hess_elec + hess_nuc`` and STOPS.
        ``kernel()`` adds ``get_dispersion()`` when the functional has a
        dispersion correction -- measured on B3LYP-D3BJ as 7.2e-4
        Hartree/Bohr^2, a 3.7 cm^-1 shift on every frequency.
      * upstream hardcodes ``hess_cls`` to the NON-DF Hessian class, so
        on a density-fitted SCF -- molbuilder's default -- it builds a
        non-DF Hessian of a DF density (0.11 cm^-1).

    Both are invisible on a functional without dispersion.  So the grid below crosses
    dispersion WITH density fitting: ticking the IR box is a request for
    an extra column, never for different frequencies.

    Runs inside ``molbuilder-pySCF`` like everything else in this file --
    pyscf lives only there.
    """
    from molbuilder.pyscf.input import pyscf_repair_command
    from molbuilder.spectra.pyscf_vibration import dipole_derivatives
    script = tmp_path / "hess_identity.py"
    script.write_text(
        _bundle_head(tmp_path, dipole_derivatives)
        + "import numpy as np\n"
        "from pyscf import gto, dft\n"
        "mol = gto.Mole(atom='N 0 0 0; H 0.8 0 0; H 0 1 0; H 0 0 1.2',\n"
        "               basis='6-31G', verbose=0).build()\n"
        "for xc in ('PBE0', 'B3LYP-D3BJ'):\n"
        "    for df in (True, False):\n"
        "        mf = dft.RKS(mol, xc=xc)\n"
        "        if df: mf = mf.density_fit()\n"
        "        mf.run()\n"
        "        ref = np.asarray(mf.Hessian().kernel())\n"
        f"        h, dmu, route = _mb_dipole_derivatives(mf, [0,1,2,3], "
        f"hessian_scope='all', compute_ir=True, compute_raman=False, "
        f"repair={pyscf_repair_command()!r})\n"
        "        print('RESULT', xc, df, route,\n"
        "              float(np.max(np.abs(h - ref))),\n"
        "              None if dmu is None else list(dmu.shape))\n",
        encoding="utf-8")
    out = _in_the_env(script)
    rows = [ln.split() for ln in out.stdout.splitlines()
            if ln.startswith("RESULT")]
    assert rows, f"probe produced nothing:\n{out.stdout}\n{out.stderr[-2000:]}"
    for _, xc, df, route, drift, *shape in rows:
        if route != "analytic":
            pytest.skip("pyscf.prop.infrared not installed in this env")
        assert float(drift) < 1e-8, (
            f"{xc} density_fit={df}: asking for IR moved the Hessian by "
            f"{float(drift):.2e} Hartree/Bohr^2")
    assert len(rows) == 4, "every functional x density-fitting combination"


@pytest.mark.engine
@needs("molbuilder-pySCF")
def test_the_rank_rule_reproduces_pyscf_on_free_molecules(tmp_path):
    """`engines/vibration.md` § 4.5, *the gate this rests on*: the one path
    -- `spectra.normal_modes.vibrational_modes`, nothing held -- must
    reproduce PySCF's own `harmonic_analysis` on free molecules to numerical
    noise, at the tolerances § 4.5 states.  Four systems, each for a reason:
    water (the ordinary case), CO2 (five motions removed, not six, with
    no linearity flag anywhere), HF (one mode, nothing to hide behind),
    methane (degenerate modes -- eigenvalues must agree, eigenvectors
    need not).

    The probe imports the path from ``mb_pyscf.pyz`` beside it, through
    the script's own head and import lines, the way the vibration script
    does (`engines/pyscf.md` § 3) -- so what is checked is the code a run
    executes, under the env that runs it.
    """
    from molbuilder.spectra.normal_modes import (frequencies_cm1,
                                                 vibrational_modes)
    script = tmp_path / "rank_gate.py"
    script.write_text(
        _bundle_head(tmp_path, vibrational_modes)
        + "import json\n"
        "import numpy as np\n"
        "from pyscf import gto, scf\n"
        "from pyscf.hessian import thermo\n"
        "SYSTEMS = {\n"
        " 'water': 'O 0 0 0.119; H 0 0.757 -0.477; H 0 -0.757 -0.477',\n"
        " 'co2': 'O 0 0 -1.16; C 0 0 0; O 0 0 1.16',\n"
        " 'hf': 'H 0 0 0; F 0 0 0.92',\n"
        " 'methane': ('C 0 0 0; H 0.629 0.629 0.629; H -0.629 -0.629 0.629;'\n"
        "             ' H -0.629 0.629 -0.629; H 0.629 -0.629 -0.629'),\n"
        "}\n"
        "for name, atom in SYSTEMS.items():\n"
        "    mol = gto.M(atom=atom, basis='sto-3g', verbose=0)\n"
        "    mf = scf.RHF(mol).run()\n"
        "    hess = np.asarray(mf.Hessian().kernel())\n"
        "    mass = np.asarray(mol.atom_mass_list(isotope_avg=True), dtype=float)\n"
        "    ref = thermo.harmonic_analysis(mol, hess, mass=mass)\n"
        "    lam, modes, pats = _mb_vibrational_modes(\n"
        "        hess, mass, mol.atom_coords(unit='Angstrom'), [],\n"
        "        ('isolated', 'isolated', 'isolated'))\n"
        "    ref_lam = np.asarray(ref['force_const_au'], dtype=float)\n"
        "    ref_w = ref['freq_wavenumber']\n"
        "    ref_cm1 = [float(w.real) if abs(getattr(w, 'imag', 0.0)) == 0\n"
        "               else -abs(float(w.imag)) for w in ref_w]\n"
        "    # mode overlap in the mass metric, ref mode i against ours, for\n"
        "    # the non-degenerate systems\n"
        "    ref_modes = np.asarray(ref['norm_mode'], dtype=float)\n"
        "    overlaps = []\n"
        "    for i in range(len(ref_lam)):\n"
        "        best = max(abs(float((mass[:, None] * ref_modes[i] * L).sum()))\n"
        "                   for L in modes)\n"
        "        overlaps.append(best)\n"
        "    print('RESULT', json.dumps({'name': name, 'n_ref': int(len(ref_lam)),\n"
        "          'n_ours': int(len(lam)), 'n_rigid': int(len(pats)),\n"
        "          'ref': sorted(ref_lam.tolist()), 'ours': sorted(lam.tolist()),\n"
        "          'ref_cm1': sorted(ref_cm1), 'overlaps': overlaps}))\n",
        encoding="utf-8")
    out = _in_the_env(script)
    rows = [json.loads(ln[len("RESULT "):]) for ln in out.stdout.splitlines()
            if ln.startswith("RESULT ")]
    assert len(rows) == 4, f"probe produced {len(rows)} rows:\n{out.stdout}\n{out.stderr[-3000:]}"
    expected_modes = {"water": 3, "co2": 4, "hf": 1, "methane": 9}
    import numpy as np
    for r in rows:
        name = r["name"]
        assert r["n_ref"] == r["n_ours"] == expected_modes[name], (name, r["n_ref"], r["n_ours"])
        assert r["n_rigid"] == 3 * {"water": 3, "co2": 3, "hf": 2, "methane": 5}[name] - expected_modes[name]
        ref, ours = np.asarray(r["ref"]), np.asarray(r["ours"])
        assert np.allclose(ours, ref, rtol=1e-8, atol=1e-13), (name, ours - ref)
        ours_cm1 = frequencies_cm1(ours)
        assert np.allclose(ours_cm1, np.asarray(r["ref_cm1"]), atol=1e-4), (name, ours_cm1, r["ref_cm1"])
        if name in ("water", "hf"):
            assert all(abs(o - 1.0) < 1e-6 for o in r["overlaps"]), (name, r["overlaps"])


def test_water_with_its_oxygen_held_reports_three_vibrations(real_water_held,
                                                             web_client,
                                                             monkeypatch):
    """The demonstrator (`science/normal-modes.md` § 7, the water row with
    O held; `engines/vibration.md` § 4.4, § 4.7): hold water's oxygen
    and half of the six numbers the old path reported were not vibrations
    -- the two hydrogens swinging about a nailed-down atom, at 15-24 cm-1
    with the two loudest infrared bands of the run.  Through the whole
    described road, the run must now report the three vibrations only,
    and say what it removed.  With infrared on,
    the held molecule's column is its stored dipole change read along the
    light, the three axes averaging back to the file's own intensity
    (`engines/vibration.md` § 4.6)."""
    # INFRARED ON -- the default -- so the held molecule's column is read
    # along the light (`engines/vibration.md` § 4.6): finite-difference
    # dipoles, the held route's, twelve small SCFs.
    d = _as_written(real_water_held)

    # THE HELD ATOMS are the structure's own label (schema 9).
    from molbuilder.structure import Structure
    assert Structure.from_dict(d["structure"]).label(FROZEN_LABEL) == [0]
    assert "frozen_atom_idxs" not in d and d["free_atom_idxs"] == [1, 2]
    freqs = sorted(m["frequency_cm1"] for m in d["modes"])
    assert len(freqs) == 3, freqs
    assert d["removed_motions"]["count"] == 3
    assert len(d["removed_motions"]["patterns"]) == 3
    # Nothing under 100 cm-1 survives: the leftovers are gone, and the three
    # that remain are the bend and the two stretches.
    assert freqs[0] > 1000.0, freqs
    assert 1400.0 < freqs[0] < 1900.0 and 3300.0 < freqs[2] < 4100.0, freqs
    th = d["thermo"]
    assert th["regime"] == "vibrational-only"
    # no pressure enters the vibrational sums, on this engine as on SIESTA,
    # and the note gives the reason the answer is vibrational-only (§ 4.7)
    assert th["pressure_atm"] is None
    assert "atoms are held" in th["note"], th["note"]
    # ONE quantity under one label here too: the vibrational sums above the
    # electronic energy, the headline a row of the grid, no gas-phase term.
    tg = th["grid"]["temperatures_K"]
    k = tg.index(th["temperature_K"])
    assert th["g_eh"] == th["grid"]["g_eh"][k]
    assert th["h_eh"] == th["grid"]["h_eh"][k]
    assert th["n_modes"] == 3 and th["n_rigid_removed"] == 3
    assert th["n_imag_excluded"] == 0
    # The reduced calculation, stated: second derivatives for the two free
    # atoms only.
    assert d["hessian_scope"] == "free" and d["n_atoms_in_hessian"] == 2
    assert d["hessian_density_fit"] is False
    # THE RELAXATION'S FORCES, the judged one over the two free hydrogens and
    # the same over every atom beside it, the held oxygen's among them
    # (§ 4.3, § 6.2): the larger set's largest is at least the smaller's.
    rel = d["relaxation"]
    assert rel["max_force_all_atoms_eh_bohr"] is not None, rel
    assert rel["max_force_all_atoms_eh_bohr"] >= rel["max_force_eh_bohr"], rel
    # THE RUN SCRIPT'S BANNER states the held atoms as prep read them from
    # the deck's own record (`execution/running-a-job.md` § 1 row 11, § 4.1):
    # one held here.  Read by its label, the padding the banner's own.
    attempt = real_water_held.attempt("freq")
    import re
    from molbuilder.runs import run_of
    wrap_log = run_of(attempt).session_log
    assert wrap_log is not None, (
        "the wrapper writes its session log beside the run")
    header = wrap_log.read_text(errors="replace")
    assert re.search(r"^\s*Held atoms\s*:\s*1 atom held\b", header, re.M), (
        header[:2500])
    # THE DIPOLE SWEEP NAMES EACH ATOM it pushes as every message names one
    # (`structure.atom_words`, `model/overview.md` § 2: its index, the word
    # *index* in it, and its element) -- the words its stop names the SCF
    # by, should a point's not converge (§ 4.3).  THE SILENT FAILURE: an
    # atom said by a bare number, read as a count from 1.
    said = run_of(attempt).stdout.read_text(errors="replace")
    for k, atom in enumerate((1, 2)):
        assert f"sweep: atom index {atom} (H) done ({k + 1}/2)" in said, \
            said[-3000:]
    # HELD, SO READ ALONG THE LIGHT (§ 4.6; `web/spectra.md` § 3.2): the
    # load door answers the stored dipole change along each axis, and the
    # three average back to the file's own orientation average -- one vector
    # read two ways.
    # Asked of the load door as the page asks it, the result's own path.
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.pages import spectra_served
    result = on_label_at(attempt, ROLE_SPECTRA)
    along = {}
    for axis in "xyz":
        got = spectra_served(web_client, monkeypatch, result,
                             infrared={"direction": axis})
        assert (got["infrared_source"], got["infrared_orientation"]) == \
            ("dipole", "held"), got.get("infrared_said")
        along[axis] = [m["intensity_km_mol"]
                       for m in got["infrared"]["modes"]]
    for k, m in enumerate(d["modes"]):
        mean = sum(along[a][k] for a in "xyz") / 3.0
        assert mean == pytest.approx(m["ir_intensity_km_mol"], rel=1e-9), \
            (m["index_1based"], along, m["ir_intensity_km_mol"])
    # Every mode is normalised and orthogonal to every removed motion in the
    # mass metric of the masses the result states (I3; science/normal-modes.md
    # § 7 point 3), and stated in one direction (§ 4.5's sign rule), read off
    # the artifact itself.
    import numpy as np
    from support.model_vibration import each_first_as_large_is_positive
    assert each_first_as_large_is_positive(
        [m["eigenvector_canonical"] for m in d["modes"]])
    masses = np.asarray(d["equilibrium"]["masses_amu"])
    free = d["free_atom_idxs"]
    sqm = np.sqrt(masses[free])
    for m in d["modes"]:
        L = np.asarray(m["eigenvector_canonical"]) * sqm[:, None]
        assert abs(float((L * L).sum()) - 1.0) < 1e-6, m["index_1based"]
        for pat in d["removed_motions"]["patterns"]:
            v = np.asarray(pat) * sqm[:, None]
            v /= np.linalg.norm(v)
            assert abs(float((L * v).sum())) < 1e-6


@pytest.mark.engine
@needs("molbuilder-pySCF")
def test_the_free_atom_hessian_is_the_free_block_of_the_full_one(tmp_path):
    """`engines/vibration.md` § 4.4: the block agrees with
    compute-everything-and-slice.  The reduced calculation asks PySCF for second
    derivatives of the free atoms only.  It must give exactly the free-free
    block of the compute-everything Hessian -- with and without a
    dispersion correction, whose Hessian term is full-size and has to be
    cut to the free atoms by hand -- and it must come back numbered by
    position in the list, which is why the deck places it by index."""
    from molbuilder.pyscf.input import pyscf_repair_command
    from molbuilder.spectra.pyscf_vibration import dipole_derivatives
    script = tmp_path / "partial_hessian.py"
    script.write_text(
        _bundle_head(tmp_path, dipole_derivatives)
        + "import numpy as np\n"
        "from pyscf import gto, scf, dft\n"
        "CASES = [\n"
        "  ('water-rhf', 'O 0 0 0.119; H 0 0.757 -0.477; H 0 -0.757 -0.477', 'sto-3g', None, [1, 2]),\n"
        "  ('nh3-b3lyp-d3bj', 'N 0 0 0; H 0.8 0 0; H 0 1 0; H 0 0 1.2', '6-31G', 'B3LYP-D3BJ', [0, 1]),\n"
        "]\n"
        "for name, atom, basis, xc, free in CASES:\n"
        "    mol = gto.M(atom=atom, basis=basis, verbose=0)\n"
        "    mf = (dft.RKS(mol, xc=xc) if xc else scf.RHF(mol)).run()\n"
        "    full = np.asarray(mf.Hessian().kernel())\n"
        f"    reduced, dmu, route = _mb_dipole_derivatives(mf, free, "
        f"hessian_scope='free', compute_ir=True, compute_raman=False, "
        f"repair={pyscf_repair_command()!r})\n"
        "    held = [i for i in range(mol.natm) if i not in free]\n"
        "    drift = float(np.max(np.abs(reduced[np.ix_(free, free)] - full[np.ix_(free, free)])))\n"
        "    zeros = float(np.max(np.abs(reduced[held])))\n"
        "    print('RESULT', name, route, drift, zeros, dmu is None)\n",
        encoding="utf-8")
    out = _in_the_env(script)
    rows = [ln.split() for ln in out.stdout.splitlines() if ln.startswith("RESULT")]
    assert len(rows) == 2, f"probe produced {len(rows)} rows:\n{out.stdout}\n{out.stderr[-3000:]}"
    for _, name, route, drift, zeros, dmu_none in rows:
        # HF: the block IS the block.  DFT: within 1.5e-5 Hartree/Bohr^2 at
        # this grid -- the response's convergence, which PySCF loosens with
        # the atoms per batch (`engines/vibration.md` § 4.4); pinned at that
        # scale so a real disagreement (1e-3 and up) cannot hide behind it.
        assert float(drift) < (1e-7 if name.endswith("rhf") else 5e-5), (name, drift)
        assert float(zeros) == 0.0, (name, zeros)
        assert route == "finite-difference" and dmu_none == "True", (name, route)


def test_the_listed_modes_get_the_probe_and_no_other(real_water_probed):
    """`engines/vibration.md` § 4.8: `explicit` gives the per-mode probe to
    the modes its list names -- "1, 3, 9"; water has three modes, so 9 names
    none: dropped from the selection and said in the run's output, the
    count known only once the Hessian is done -- and each probed mode's
    nodes said there with the largest move its outer nodes make, an SCF and
    a window at each node.  (A list the reader cannot take is refused at
    prep: `tests/data/the_deck.toml`.)

    MUTATION THIS MUST FAIL AGAINST: the deck's constant written as
    `list(cfg.es_explicit_indices)`.
    """
    d = _as_written(real_water_probed)
    from molbuilder.runs import run_of
    out = run_of(real_water_probed.attempt("freq")).stdout
    said = out.read_text(errors="replace")
    assert "no mode numbered [9]" in said, said[-3000:]
    assert d["phase_es"] == "complete", d["phase_es"]
    assert d["phase_raman"] == "not requested"
    probed = sorted(m["index_1based"] for m in d["modes"]
                    if m["electronic_structure"] is not None)
    assert probed == [1, 3], probed
    assert d["selected_mode_idxs_1based"] == [1, 3]
    for m in d["modes"]:
        es = m["electronic_structure"]
        if es is None:
            continue
        # an SCF and an orbital window at each of its three nodes, the
        # outer nodes said with the largest move they make (§ 4.8)
        assert len(es["scf_energies_eh"]) == 3, es
        assert all(np.isfinite(e) for e in es["scf_energies_eh"]), es
        assert all(es["mo_energies_eh"]), es
        # the wavenumber in the units table's spelling (`units.UNIT_ON_A_PAGE`)
        assert re.search(rf"Mode {m['index_1based']} \([\d.]+ cm⁻¹\) at "
                         rf"300 K: nodes q = [^\n]*; the outer nodes move an "
                         rf"atom by at most [\d.]+ Å", said), said[-3000:]


@makes_a_real_run("module", "molbuilder-pySCF")
def stated_from_its_relaxation(real_charged_formate, tmp_path_factory):
    """A PySCF vibration of a structure saved from a finished SIESTA
    relaxation -- the shared charged formate's pair, its run's record in its
    ``info.calculation`` -- stated already relaxed: `freq` launched and
    waited on (`support.real_runs.water_vibration`, the one maker)."""
    return water_vibration(tmp_path_factory, "stated",
                           structure=real_charged_formate.pair,
                           settings={"already_relaxed": True})


def test_a_frame_set_of_a_structure_stated_relaxed_states_its_record(
        stated_from_its_relaxation, real_charged_formate, tmp_path_factory):
    """`engines/vibration.md` § 5.10 ③: a frame set's frame 0 states the
    record of the relaxation its geometry came from -- where the structure
    was stated already relaxed, the record that structure states, its
    ``info.calculation`` -- on either engine.  The silent failure (F12's
    review, F-D2): on PySCF, whose deck has no SIESTA vibration block, the
    stated structure's record was never read, and the set cited no
    relaxation."""
    from support.real_runs import road_at
    from support.road import molbuilder
    from molbuilder.workingcopy_structure import StructureCodec
    run = stated_from_its_relaxation
    with road_at(run.tree.parent, tmp_path_factory):
        r = molbuilder("frameset", "from-mode",
                       str(run.attempt("freq").relative_to(run.tree)),
                       "--mode", "1", "--temperature", "300",
                       "--out", "P/structure/frames.xyz")
    assert r.exit_code == 0, r.output
    written = StructureCodec().load(run.tree / "P/structure/frames.xyz",
                                    frames=True)
    stated = StructureCodec().load(real_charged_formate.pair)
    assert written.info["calculation"] == stated.info["calculation"], (
        written.info.get("calculation"))


@makes_a_real_run("module", "molbuilder-pySCF")
def unconverged(tmp_path_factory):
    """The road's water stated relaxed, its SCF allowed one cycle
    (``scf_max_cycle = 1``, set as a person sets it) -- too few for its
    equilibrium SCF to converge -- prepared, and launched as a person
    launches it, whatever the run then does."""
    from support.real_runs import RealRun, on_the_road, taken, typed
    from support.road import (WATER, described, set_by_the_person,
                              structure_saved)
    with on_the_road(tmp_path_factory, "unconverged",
                     engine="pyscf") as tree:
        bundle = described(tree, "P/spectrum/unconverged",
                           structure=structure_saved(tree, WATER), name="W",
                           calculation="vibration", engine="pyscf",
                           execution={"threads": 1})
        set_by_the_person(bundle, {"already_relaxed": True,
                                   "scf_max_cycle": 1})
        run = RealRun(tree=tree, bundle=bundle)
        taken(run, "prep freq", "prep", "task", "--group", "1",
              "--target", "this")
        typed(run, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
    return run


def test_a_run_whose_scf_cannot_converge_ends_failed_saying_which(
        unconverged):
    """`engines/vibration.md` § 4.3: the equilibrium SCF halts the run
    unconditionally when it does not converge, and the stop is an error
    naming the SCF -- so the run reads *failed*, with that reason, where its
    status is read (`execution/running-a-job.md` § 4.2: *failed -- "stopped
    before its end: <the line that stopped it>"*), never a clean end with
    no reason.  THE SILENT FAILURE: a stop the run's readers take for a
    clean end -- a `SystemExit` reaches no `excepthook`, so the progress log
    closed *concluded* and the run read failed with no word of why.
    MUTATION THIS MUST FAIL AGAINST: the stop raised as `SystemExit`."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.runstatus import jobset_status
    row = next(iter(jobset_status(
        open_calculation(unconverged.bundle)).stages))
    assert row.state == "failed", (row.state, row.detail)
    assert (row.detail or "").startswith("stopped before its end: "), \
        row.detail
    assert "the equilibrium SCF did not converge" in row.detail, row.detail


def _water_on_the_gpu(tmp_path_factory, name: str, structure):
    """``structure``, a water, described as a vibration on PySCF in a tree of
    its own, its run card asking the GPU (``use_gpu`` with one device: a GPU
    run states how many, `execution/gpu.md` G5) on one thread, infrared and
    Raman off -- the Hessian is the subject -- prepared and launched as a
    person launches it, whatever the run then does."""
    from support.real_runs import RealRun, on_the_road, taken, typed
    from support.road import described, set_by_the_person, structure_saved
    with on_the_road(tmp_path_factory, name, engine="pyscf") as tree:
        bundle = described(tree, f"P/spectrum/{name}",
                           structure=structure_saved(tree, structure),
                           name="W", calculation="vibration", engine="pyscf",
                           execution={"threads": 1, "use_gpu": True,
                                      "gpu_count": 1})
        set_by_the_person(bundle, {"compute_ir": False,
                                   "compute_raman": False})
        run = RealRun(tree=tree, bundle=bundle)
        taken(run, "prep freq", "prep", "task", "--group", "1",
              "--target", "this")
        typed(run, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
    return run


@makes_a_real_run("module", "molbuilder-pySCF", GPU)
def held_on_the_gpu(tmp_path_factory):
    """The road's water with its oxygen held, on the GPU
    (:func:`_water_on_the_gpu`) -- where an NVIDIA GPU is visible."""
    from support.road import WATER
    return _water_on_the_gpu(tmp_path_factory, "held-gpu",
                             {**WATER, "regions": {"frozen_atoms": [0]}})


@makes_a_real_run("module", "molbuilder-pySCF", GPU)
def free_on_the_gpu(tmp_path_factory):
    """The road's water, nothing held, on the GPU
    (:func:`_water_on_the_gpu`) -- where an NVIDIA GPU is visible."""
    from support.road import WATER
    return _water_on_the_gpu(tmp_path_factory, "free-gpu", WATER)


def _ended(run):
    """How ``run``'s stage ended, as its status is read, its result as the run
    wrote it, and what the run printed."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.runstatus import jobset_status
    from molbuilder.runs import run_of
    row = next(iter(jobset_status(open_calculation(run.bundle)).stages))
    said = run_of(run.attempt("freq")).stdout.read_text(errors="replace")
    return row, said


def test_a_held_water_on_the_gpu_takes_its_hessian_on_the_cpu(
        held_on_the_gpu):
    """`engines/vibration.md` § 4.4: with atoms held, the Hessian over the
    free atoms is taken from a mean field rebuilt once on the CPU without
    density fitting -- gpu4pyscf's Hessian takes only every atom (its
    ``hess_elec`` asserts the list is the whole molecule), PySCF's
    density-fitted one no list -- so a GPU run that holds atoms finishes,
    its SCFs on the GPU, its three modes reported, the run saying what it
    rebuilt.  THE SILENT FAILURE: every GPU vibration with atoms held
    relaxing on the GPU, then dying at its Hessian with gpu4pyscf's bare
    ``AssertionError`` -- the reduced route's mean field kept on the GPU.
    MUTATION THIS MUST FAIL AGAINST: the reduced route's mean field built
    where the SCF's was (v2.94.1)."""
    row, said = _ended(held_on_the_gpu)
    assert row.state == "finished", (row.state, row.detail, said[-3000:])
    assert "rebuilding the mean field for the Hessian on the CPU without " \
           "density fitting" in said, said[-3000:]
    # NO GAP OF THE DEVICE SAID: the polarizability is PySCF's CPU one by
    # choice (`engines/pyscf.md` § 2a), and this run asks no Raman -- 2.94.1
    # printed a "coverage gap" of it on every GPU run.
    assert "coverage gap" not in said, said[-3000:]
    d = _as_written(held_on_the_gpu)
    assert d["runtime_info"]["gpu_used"] is True, d["runtime_info"]
    assert d["phase_frequencies"] == "complete" and len(d["modes"]) == 3, \
        (d["phase_frequencies"], len(d["modes"]))
    assert (d["hessian_scope"], d["hessian_density_fit"]) == ("free", False)


def test_a_free_water_on_the_gpu_takes_its_hessian_where_its_scf_ran(
        free_on_the_gpu):
    """`engines/vibration.md` § 4.4: with nothing held, the Hessian is the
    SCF's own mean field's where gpu4pyscf takes the Hessian of its class
    -- the run's check before its Hessian says which -- and is rebuilt on the CPU
    only where it does not; either way the run finishes with water's three
    modes, density fitted as asked.  THE SILENT FAILURE: a free molecule on
    the GPU rebuilt on the CPU for nothing, or its Hessian taken off the
    GPU class it was told it had."""
    row, said = _ended(free_on_the_gpu)
    assert row.state == "finished", (row.state, row.detail, said[-3000:])
    takes = "GPU: gpu4pyscf takes analytic Hessian of RKS" in said
    assert takes or "GPU: gpu4pyscf takes no analytic Hessian of RKS" \
        in said, said[-3000:]
    rebuilt = "rebuilding the mean field for the Hessian on the CPU" in said
    assert rebuilt is not takes, said[-3000:]
    # ...and no gap of the device said (as the held run's).
    assert "coverage gap" not in said, said[-3000:]
    d = _as_written(free_on_the_gpu)
    assert d["runtime_info"]["gpu_used"] is True, d["runtime_info"]
    assert len(d["modes"]) == 3 and d["hessian_scope"] == "all", d["modes"]
    assert d["hessian_density_fit"] is True
