"""The vibration kind on SIESTA, through the whole described road: one stage,
one run in phases.

``molbuilder describe --engine siesta --calculation vibration`` → ``prep task``
→ ``launch task --mode direct`` on this workstation, and nothing after it: the
road's CO2 (`support.road.CO2`), listed O O C with the carbon held.  The one
stage `freq` runs as ONE RUN IN PHASES (`engines/vibration-siesta-run.md`): its
`relax` call, its `fc` call nudging the two oxygens at the geometry the
relaxation reached, and its optical calls -- every mode's, the two stretches'
run and the bends' left out -- each a SIESTA call in a folder of its own below
the run, walked by one job; the
modes derived BY THE JOB -- the `fc` call's record step, `mb_vibration.pyz`,
run by each call's run script with the job's own python, which cannot import
molbuilder -- through the one path both engines share (`engines/vibration.md` § 5.5, I22, I23).
The carbon is LAST in the input, so the held-first order the decks are
written in is a 3-cycle (`support.road.CO2_HELD_FIRST`), and the result comes
back in your order through the order record its deck states
(`model/atom-index.md` § 4.2, I5, I7).

WHAT THE PHYSICS SAYS OF IT.  The molecule lies along z.  Six free
coordinates; the carbon held on the axis leaves two whole-body motions -- the
turns about it, about x and about y -- so four modes (`science/normal-modes.md`
§ 3.1): a bend pair, degenerate by the molecule's symmetry, moving the
oxygens in the (x, y) plane, and two stretches along z.

MUTATIONS THIS MUST FAIL AGAINST: a run script that does not run its
record step (the launch then ends with no spectrum, and no optical call is
planned); a bundle missing a member (the job's python cannot import it, and
the job fails); a plan step that writes the force-constant call's
coordinates from the structure rather than the relaxation (the geometry in
the result is the input's); a record step reading no order record from its
deck (the result's oxygens then stand where the carbon is); a last point's
end that does not send the run's `finish` (the notification record lists
`start` alone).

The roads: one per state of the person's one box (`engines/vibration.md`
§ 2.2) -- unticked, the run relaxes first (the shared run,
`support.real_runs.vibration`, which the relaxation's and the monitor's
e2e read too), its `fc` call at the geometry `relax` reached, one mode's
optical calls after it; ticked, the run is the `fc` call alone, at the
geometry as given -- then a displacement sweep (§ 5.9), on the unticked
calculation; and the unticked run stopped by the person once its force
constants and its first optical call ended, then launched again warm
(`engines/vibration-siesta-run.md` § 6), on a copy of it -- and, on another copy, launched again warm
under a wall already passed, each optical call it runs failing alike
(`run-reports.md` § 2.9); on a third copy, launched again cold while a prep
of another release writes the stage's optical deck again
(`prepared_again_while_it_goes`, `engines/vibration-siesta-run.md` § 2, *A run keeps its files*); and
the road's H2, one free atom, its one mode's Raman under half of its
zero-point amplitude (`by_half_its_zero_point_amplitude`, `engines/vibration-siesta-run.md` § 3);
a force-constant call continued over runs (`continued_fc`, `engines/vibration-siesta-run.md` § 6):
ticked's CO2 with its optical calls, stopped in its second oxygen, launched
again and stopped before that atom was whole, launched again to the call's
end and stopped in its optical calls, then taken over to its end; and, on
another copy of the shared run, launched again cold and stopped in its
force constants before an atom was whole (`stopped_in_fc`); and the
stopped run without its result, as its own job or an earlier molbuilder's
leaves it, rebuilt (`_consolidated`).
The optical calls' data file is read beside the index and the result
(`engines/vibration-siesta-run.md` § 8).  The ticked road's result is then opened on the Results tab,
in a browser.

Needs the ``molbuilder-siesta`` env + conda hook on this machine; skipped
cleanly anywhere else.  Each force-constant call is thirteen single points of
CO2 on one rank, about a minute and a half here, each optical call some 25 s,
and the module launches thirteen runs beside the shared one -- the ticked, the
sweep's second stage, the stopped, the two launched after it, warm and
under the wall, the one prepared again while it goes, the four of the call
continued over runs, the one stopped in its force constants, the H2 under
the zero-point step (some 50 s), and a hydrogen wire repeating along z, its
force-constant call alone (`support.real_runs.periodic_vibration`, some
20 s), whose modes read and take other masses in the box the block was
computed in (`process/testing.md` tier 3: each run made once a pass).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

from support.real_runs import (RealRun, co2_vibration, copy_of,
                               makes_a_real_run, notified, on_the_road,
                               prepped, road_at, stage_status,
                               stopped_by_its_line, swept, taken, told, typed)
from support.model_vibration import M_D
from support.road import set_by_the_person
from support.road import (CO2, CO2_HELD_FIRST, all_written,
                          co2_in_the_persons_order, each_push_along_its_mode)
from support.tooling import expect
from molbuilder.runfiles import SIESTA_EIG, SIESTA_EPSIMG, SIESTA_FC
from molbuilder.spectra.activity import CLASS_PARTIAL
from molbuilder.structure import FROZEN_FOR_SPECTRUM_LABEL, FROZEN_LABEL


#: q0² · ν̃ for every mode: the zero-point amplitude in mass-weighted units is
#: q0 = sqrt(ħ / 2ω), so q0² ν̃ = ħ / (4π c) -- CODATA 2018's ħ, c and atomic
#: mass unit, in amu Å² cm⁻¹ (`engines/vibration.md` § 6.6).
_ZERO_POINT = 1.054571817e-34 / (4 * np.pi * 2.99792458e10
                                 * 1.66053906660e-27 * 1e-20)

#: The modes the shared run's *Raman for* picks -- its range, the two
#: stretches, modes 3 and 4 of four, 1-based (`support.real_runs.CO2_OPTICAL`):
#: on with no line in the stage's weights, the bends off
#: (`engines/vibration-raman.md` § 3).
_ON_MODES = [3, 4]
#: Every mode, each planned (`engines/vibration-raman.md` § 3).
_EVERY_MODE = [1, 2, 3, 4]
#: Its optical calls' folders: frame 0, then every mode's two sides.
_OPTICAL_CALLS = tuple(f"f{k:03d}" for k in range(1 + 2 * len(_EVERY_MODE)))
#: ...those that run: the equilibrium and the stretches' sides -- the bends'
#: left out.
_RUN_CALLS = ("f000", "f005", "f006", "f007", "f008")


@makes_a_real_run("module", "molbuilder-siesta")
def unticked(real_co2_vibration, tmp_path_factory):
    """The box unticked: a copy of the shared run's calculation
    (`support.real_runs.copy_of`), on which, in order -- `summarize` asked
    of one stage; `freq` launched again, warm, with every call done and the
    result written; then a displacement sweep (`support.real_runs.swept`,
    `engines/vibration.md` § 5.9), its `freq_half` taking `freq`'s
    relaxation over -- the stage stating a relaxation tolerance of its own,
    :data:`FREQ_HALF_RELAX_FORCE_TOL`, as a person sets it on Task setup's
    stage table, which a relaxation taken over never ran to.  What each
    step answered is written down by its name."""

    def on_the_run(run):
        with road_at(run.tree.parent, tmp_path_factory):
            typed(run, "summarize", "summarize", "task")
            typed(run, "launch freq again", "launch", "task", "--stage",
                  "freq", "--mode", "direct", "--foreground", "--yes")
            swept(run, overrides={
                "relax_force_tol": FREQ_HALF_RELAX_FORCE_TOL})
    return copy_of(real_co2_vibration, "unticked", on_the_run)


#: THE SWEEP'S LATER STAGE'S OWN RELAXATION TOLERANCE, eV/Å -- twice the
#: vibration's recommended 0.01 `freq` relaxes to: a stage setting of its
#: own, which its force-constant deck states, while the relaxation it takes
#: over ran to `freq`'s.
FREQ_HALF_RELAX_FORCE_TOL = 0.02


@makes_a_real_run("module", "molbuilder-siesta")
def by_half_its_zero_point_amplitude(tmp_path_factory):
    """The road's H2, its one free atom displaced, stated relaxed, on
    `support.real_runs.QUICK`'s mesh and basis, one rank, one thread, its
    one mode's Raman asked under the Raman step *half of each mode's
    zero-point amplitude* (`engines/vibration-raman.md` § 1): its `fc` call and
    three optical calls, `freq` prepared and launched."""
    from support.real_runs import QUICK, prepped
    from support.road import H2, described, structure_saved
    with on_the_road(tmp_path_factory, "zero-point-step") as tree:
        bundle = described(tree, "P/spectrum/H2zp",
                           structure=structure_saved(tree, H2), name="H2zp",
                           calculation="vibration",
                           execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, {
            "already_relaxed": True, "compute_raman": True,
            "raman_step": "zero_point_fraction", "optical_mesh": [1, 1, 1],
            **{k: QUICK[k] for k in ("mesh_cutoff", "basis_size",
                                     "pao_energy_shift", "max_scf_iter")}})
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep freq", stages=("freq",))
        taken(run, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
    return run


#: The notes the stated-relaxed run's structure is saved with: one of the
#: person's, and the two records of a run it came out of, which stay behind
#: (a relaxation record with no fingerprint is no record to the gate:
#: `validation/sidecar.py`, so the ticked run's prep is told what it is
#: told without it).
NOTES = {"source": "drawn on the Builder page",
         "calculation": {"source": "an earlier run"},
         "relaxation": {"source": "an earlier run"}}


@makes_a_real_run("module", "molbuilder-siesta")
def ticked(tmp_path_factory):
    """The box ticked, on the road: the template's `already_relaxed` true
    and its temperature 350 K, `freq` prepared and launched -- one run, its
    `fc` call alone -- each answer written down."""
    with on_the_road(tmp_path_factory, "ticked") as tree:
        run = RealRun(tree=tree, bundle=co2_vibration(tree, info=NOTES))
        set_by_the_person(run.bundle, {"already_relaxed": True,
                                       "temperature_K": 350.0})
        prepped(run, "prep freq", stages=("freq",))
        taken(run, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
    return run


def _deck_of(call):
    """The deck the SIESTA call in ``call`` read, through the run door
    (`runs.run_of`), as the engine read it -- its coordinates block inlined
    from the file beside it (`parse.fdf.read_deck`): ``(scalars, blocks,
    run)``."""
    from molbuilder.parse.fdf import read_deck, read_fdf
    from molbuilder.runs import run_of
    run = run_of(call)
    return (*read_fdf(read_deck(run.deck)), run)


def _said(deck, key):
    """What the deck (:func:`_deck_of`) sets ``key`` to, as fdf reads it."""
    from molbuilder.parse.fdf import fdf_key
    return deck[0].get(fdf_key(key), [])


def _deck_coordinates(deck):
    """The deck's own coordinate block (:func:`_deck_of`), as SIESTA reads
    it."""
    from molbuilder.parse.fdf import fdf_key
    rows = deck[1][fdf_key("AtomicCoordinatesAndAtomicSpecies")]
    return np.array([[float(x) for x in r[:3]] for r in rows])


def _the_run(run, stage: str = "freq", n: int = 0):
    """Run ``n`` of ``stage`` as `jobset status` reads it -- the one status
    door (`support.real_runs.stage_status`), which reads the stage's newest
    run, so ``n`` must be it: finished, every call done or left out (rule
    7) and its finish ended; and its folder."""
    status = stage_status(run.bundle, stage)
    folder = run.attempt(stage, n)
    assert status.attempt == folder.name, (
        f"the status door read {status.attempt}, not {folder.name}")
    assert status.state == "finished", (status.state, status.detail)
    assert all(p["done"] or p["state"] == "left out"
               for p in status.points), status.points
    return status, folder


def _the_result(run, stage: str = "freq", n: int = 0):
    """The spectrum the launch left at the run's root -- written by the
    job's own record step, so its run finished only with it
    (`engines/vibration-siesta-run.md` § 3: the step's failure is the job's) --
    the run read through the one status door (:func:`_the_run`), its
    result through the one door for a result on the label
    (`runs.on_label_at`), read by its reader (`sidecars.spectra.parse_spectra_json`, which
    refuses a derived value its inputs contradict), as it states itself."""
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.sidecars.spectra import parse_spectra_json
    _status, folder = _the_run(run, stage, n)
    out = on_label_at(folder, ROLE_SPECTRA)
    assert out is not None and out.is_file(), (
        "the launch ended without the spectrum at the run's root: the job "
        "did not finish its own calculation")
    return parse_spectra_json(str(out)).to_dict()


def _index_of(run, stage: str = "freq", n: int = 0) -> dict:
    """The run's index -- its calls, what each is, how each ended, the
    finish -- read by its one reader where its one door places it
    (`runpoints.index_of`, `read_index`; `execution/runs-of-points.md`
    § 2.3)."""
    from molbuilder.jobset.naming import stage_home
    from molbuilder.runpoints import index_of, read_index
    from molbuilder.task import of as task_of
    names = stage_home(run.bundle, task_of(run.bundle), stage).names
    path = index_of(run.attempt(stage, n), names)
    assert path is not None, "the run holds no index of its calls"
    return read_index(path)


def _spectra_held(run: Path) -> dict:
    """Each optical call whose spectrum the data file at ``run``'s root
    holds, by its place below the run, and that spectrum -- none where the
    run holds no such file yet."""
    from molbuilder.runfiles import ROLE_OPTICAL
    from molbuilder.runs import on_label_at
    from molbuilder.spectra.optical_data import read_optical_data
    path = on_label_at(run, ROLE_OPTICAL)
    return {} if path is None else {
        f["call"]: f["eps2"] for f in read_optical_data(path)["frames"]
        if f.get("eps2") is not None}


def _the_optical_record(run, computed_in, n: int = 0):
    """THE RAMAN PHASE'S RECORD of run ``n`` of `freq`, and the three records
    of it agreeing (`engines/vibration-siesta-run.md` § 8, `engines/vibration.md` § 6.2): the run's
    data file, at its root -- read by its reader
    (`spectra.optical_data.read_optical_data`) and by `xarray.load_dataset`,
    as a person's script reads it -- lists the index's optical calls in the
    index's order, each frame of ``computed_in`` computed -- every other
    the fill, no run that computed it and no file, its mode off
    (`engines/vibration-raman.md` § 3) -- its
    mode, side and `δQ` the index's, the run that computed it
    ``computed_in[<call>]``, and its
    spectrum the call's own `.EPSIMG` as the parse registry reads it
    (`postprocess.parse`); the result (:func:`_the_result`) cites the file
    by its bytes' sha256, each mode's frequency and `δQ`, the selection,
    the light's direction and `δ` as the file states them -- each call's
    state its run's, never the file's; and each push stands along
    the result's own mode, its mass-weighted coordinate side x `δQ` (`engines/vibration.md` § 4.5,
    `engines/vibration-raman.md` § 2).  Returns ``(result, data, calls)``."""
    import xarray
    from molbuilder.persist import sha256_of
    from molbuilder.postprocess import parse as through_the_registry
    from molbuilder.runfiles import ROLE_OPTICAL
    from molbuilder.runs import on_label_at, run_of
    from molbuilder.runpoints import entry_of
    from molbuilder.siesta.vibration_phases import OPTICAL, calls_of
    from molbuilder.spectra.optical_data import read_optical_data
    d = _the_result(run, n=n)
    folder = run.attempt("freq", n)
    index = _index_of(run, n=n)
    calls = [c for c in calls_of(index) if c.phase == OPTICAL]
    path = on_label_at(folder, ROLE_OPTICAL)
    assert path is not None, \
        "the run left no data file of its optical calls at its root"
    cited = d["optical"]
    assert (cited["data_file"], cited["data_sha256"]) == (
        path.name, sha256_of(path)), cited
    data = read_optical_data(path)
    frames = data["frames"]
    assert [f["call"] for f in frames] == [c.rel for c in calls], frames
    grid = np.asarray(data["photon_energy_ev"])
    ds = xarray.load_dataset(path, group="frames")
    assert ds["eps2"].dims == ("frame", "photon_energy_ev", "spin")
    # EACH CHANNEL'S FERMI LEVEL, one a channel, a number for every
    # finished frame (`engines/vibration-siesta-run.md` § 8: `fermi_level_ev(frame, spin)` -- each
    # channel's own under Spin.Fix, else the one Ef they share).  THE
    # SILENT FAILURE (2.58.0): frames that recorded no Fermi level -- a
    # fill (NaN) where SIESTA printed one.
    assert ds["fermi_level_ev"].dims == ("frame", "spin")
    ran = [k for k, c in enumerate(calls) if c.name in computed_in]
    assert np.isfinite(ds["fermi_level_ev"].values[ran]).all(), \
        ds["fermi_level_ev"].values
    assert all(f["fermi_level_ev"] is not None
               and len(f["fermi_level_ev"]) == len(data["spin"])
               for f, c in zip(frames, calls) if c.name in computed_in), frames
    for k, (f, c) in enumerate(zip(frames, calls)):
        row = entry_of(index, c.rel)
        if c.name not in computed_in:
            # LEFT OUT, its mode off: no result -- its spectrum the fill --
            # no run that computed it, and nothing ran there.
            assert (f["eps2"], f["computed_in"]) == (None, ""), (c.rel, f)
            assert run_of(folder / c.rel).on_label(SIESTA_EPSIMG) is None, \
                c.rel
            continue
        assert (f["mode"], f["side"], f["dq_amu12_ang"]) == (
            c.mode, int(c.side or 0), row["facts"].get("dq_amu12_ang")), \
            (f, row)
        assert f["computed_in"] == computed_in[c.name], (c.rel, f)
        got = through_the_registry(run_of(folder / c.rel).on_label(SIESTA_EPSIMG))
        assert got.result_kind == "dielectric" and list(got.spin) == \
            data["spin"], got.spin
        assert np.array_equal(got.energy_ev, grid), c.rel
        assert np.array_equal(f["eps2"], got.eps2), c.rel
        assert np.array_equal(ds["eps2"].values[k], got.eps2.T), c.rel
        # ITS SCF COUNT AND DRUDE TERM BY THEIR NAMES IN THE FILE
        # (`model/datafiles.md` § 9.3): the SCF rows of the call's own
        # output's last step, as the SIESTA parser reads them, and the
        # call's own .EPSIMG header.
        from molbuilder.parse.engines.siesta_reader import read_output
        steps = read_output(run_of(folder / c.rel).stdout).finish()["steps"]
        last = next(s for s in reversed(steps) if s.get("coords"))
        assert int(ds["scf_cycles"].values[k]) == \
            len(last.get("scf_history") or ()), c.rel
        assert np.allclose(ds["drude_wp2_eh2"].values[k],
                           got.drude_wp2_ha2), c.rel
        # ITS KOHN-SHAM HOMO-LUMO GAP (`engines/vibration-raman.md` § 4, item 6): the
        # call's own `.EIG` read by sisl -- another reader of SIESTA's file
        # than molbuilder's -- each channel's lowest level above the frame's
        # Fermi level less its highest below, positive on a molecule; and
        # the registry reads the file as eigenvalues.  THE SILENT FAILURE: a
        # gap no one can trace to the call's own states, or none recorded.
        import sisl
        eig = run_of(folder / c.rel).on_label(SIESTA_EIG)
        sile = sisl.get_sile(str(eig))
        levels = sile.read_data() + sile.read_fermi_level()
        expect = [float(lv[lv > ef].min() - lv[lv < ef].max())
                  for lv, ef in zip(levels, f["fermi_level_ev"])]
        assert all(g > 0 for g in expect) and f["homo_lumo_gap_ev"] == \
            pytest.approx(expect, abs=1e-9), (c.rel, f["homo_lumo_gap_ev"],
                                              expect)
        assert through_the_registry(eig).result_kind == "eigenvalues", c.rel
    assert ds["homo_lumo_gap_ev"].dims == ("frame", "spin")
    # THE ENGINE THAT COMPUTED THE CALLS, said once (`model/datafiles.md`
    # § 3a): the version every call's own output states, in the file's
    # `engine_version` and its source.  THE SILENT FAILURE: a file naming
    # no version, or another, while SIESTA printed its own.
    from molbuilder.parse.engines.siesta_reader import read_output
    printed = {read_output(run_of(folder / c.rel).stdout)
               .finish()["runtime_info"]["siesta_build"]["version"]
               for c in calls if c.name in computed_in}
    assert len(printed) == 1 and "" not in printed, printed
    whole = xarray.load_dataset(path)
    assert [whole.attrs["engine_version"], data["engine_version"]] == [
        *printed, *printed], whole.attrs
    assert f"computed by SIESTA {next(iter(printed))}" in \
        whole.attrs["source"], whole.attrs["source"]
    # ...AND THE RESULT'S OWN DATA FILE BESIDE IT, in the same words (the
    # engine table's, the user, 2026-11-22): one run, one name for its engine.
    from molbuilder.runfiles import ROLE_SPECTRA_DATA
    spectra_nc = next(path.parent.glob(f"*{ROLE_SPECTRA_DATA}"))
    assert "computed by SIESTA " in xarray.load_dataset(
        spectra_nc).attrs["source"], spectra_nc.name
    settings = data["settings"]
    assert (cited["direction"], cited["selection"], cited["displacement_ang"],
            cited["step"]) == (settings["direction"], settings["selection"],
                               settings["delta_ang"], settings["step"]), (
        cited, settings)
    assert cited["modes"] == [
        {"mode": f["mode"], "frequency_cm1": f["frequency_cm1"],
         "dq_amu12_ang": f["dq_amu12_ang"]}
        for f in frames if f["side"] == 1], cited
    each_push_along_its_mode(d, frames)
    return d, data, calls


def _common_assertions(d, *, optical: bool):
    from molbuilder.spectra.results import SCHEMA_VERSION
    assert d["engine"] == "siesta" and d["schema_version"] == SCHEMA_VERSION
    co2_in_the_persons_order(d)
    assert d["hessian_scope"] == "free" and d["n_atoms_in_hessian"] == 2
    # the two turns about the held carbon, about x and about y; four modes
    # left
    assert d["removed_motions"]["count"] == 2
    _a_bend_pair_and_two_stretches(d["modes"])
    assert d["equilibrium"]["mo_energies_eh"] is None
    assert d["thermo"]["regime"] == "vibrational-only"
    # the frequencies are this route's whole answer; the probe was never
    # asked of it (vibration.md § 4.9); Raman is the optical phase's, where
    # it ran -- complete once every optical call ended, its step δ the
    # force constants' own, the `.FC` header's (§ 6.2; `engines/vibration-siesta-run.md` § 3)
    assert d["phase_frequencies"] == "complete"
    assert d["phase_es"] == "not requested"
    assert d["raman_route"] == ("optical" if optical else "none"), d
    if optical:
        assert d["phase_raman"] == "complete", d["phase_raman"]
        assert d["raman_fd_step_ang"] == \
            d["engine_metadata"]["fc_displacement_ang"], d["raman_fd_step_ang"]
    else:
        assert d["phase_raman"] == "not requested"
        assert d["raman_fd_step_ang"] is None and d["optical"] is None
        assert d["modes"][0]["raman_activity_a4_amu"] is None
    assert "Head1997" in d["bibliography_keys"]
    # R5 on this route: the reference-step forces judged by the tolerance
    # the geometry is relaxed to (vibration.md § 5.5) -- the stage's own,
    # the template's when ticked: the kind's recommended 0.01 eV/A
    assert d["engine_metadata"]["reference_force_criterion_ev_ang"] == 0.01
    # the mass-calibrated displacement a transport step displaces along
    for m in d["modes"]:
        assert (m["zero_point_amplitude_amu12_ang"] ** 2
                * m["frequency_cm1"]) == pytest.approx(_ZERO_POINT,
                                                       rel=1e-3), m
    _states_its_masses_and_derived_values(d)
    # no strength is computed from the force constants alone, so no mode
    # can be placed in a channel (`engines/vibration.md` § 6.5)
    assert {m["activity_class"] for m in d["modes"]} == {CLASS_PARTIAL}
    _states_its_charges_and_their_infrared(d)


def _states_its_charges_and_their_infrared(d):
    """`engines/vibration.md` § 5.10 ②, § 6.2: the result states every
    atom's charge at every force-constant step, by both partitions -- the
    reference, then each oxygen along x, y, z, side -1 before +1, by user
    index (the deck is a 3-cycle of the input) -- each step's charges
    summing to zero, the cell being neutral, and at the reference the
    oxygens negative and the carbon positive under both.  The infrared
    derived from them (`science/vibrational-optical-response.md` § 2) is
    the free atoms' -- the two oxygens, the carbon held (`web/spectra.md`
    § 3.2) -- and reads what holds exactly for any geometry along the axis,
    relaxed or not: a field along z sees no bend, a field along x no
    stretch; each stretch's dipole change along z opposes the oxygens' net
    motion along it -- negative charge moved; and the oxygens' charge
    changes only as the held carbon's does, the cell neutral: no bend moves
    any, a plane through the axis turning each bend into its own negative,
    while the stretches move charge between the oxygens and the carbon.
    (How silent the symmetric stretch reads depends on the
    mesh, which tells the two oxygens apart -- 0.5 % of the other at this
    test's 150 Ry, 6.5e-8 at 500 Ry, the method's § 7 -- so it is not
    asserted.)

    MUTATIONS THIS MUST FAIL AGAINST: the result's steps out of SIESTA's
    order -- an axis swapped lights a forbidden band, a side swapped turns
    each stretch's sign -- or a step's charges left in the deck's order,
    which puts the carbon's charge on an oxygen; the view taken over the
    whole molecule, which, neutral, moves no charge in any mode."""
    from molbuilder.spectra.infrared import infrared_view
    from molbuilder.spectra.results import SpectraResults
    pc = d["partial_charges"]
    assert pc is not None and sorted(pc["charges_e"]) == ["hirshfeld",
                                                          "voronoi"]
    assert [(s["atom"], s["axis"], s["side"]) for s in pc["steps"]] == (
        [(None, None, 0)] + [(a, axis, side) for a in (0, 1)
                             for axis in "xyz" for side in (-1, 1)])
    for name, rows in pc["charges_e"].items():
        assert len(rows) == 13 and all(len(r) == 3 for r in rows), name
        assert max(abs(sum(r)) for r in rows) < 1e-3, name
        assert rows[0][0] < 0 and rows[0][1] < 0 and rows[0][2] > 0, \
            (name, rows[0])
    result = SpectraResults.from_dict(d)
    oxygens_z = [float(np.asarray(m["eigenvector_canonical"])[:, 2].sum())
                 for m in d["modes"]]
    for partition in ("hirshfeld", "voronoi"):
        view = infrared_view(result, direction="z", partition=partition)
        assert (view.atoms_label, view.atoms) == ("the free atoms", (0, 1))
        along_z = view.modes
        along_x = infrared_view(result, direction="x",
                                partition=partition).modes
        stretch = max(m.intensity_km_mol for m in along_z[2:])
        bend = max(m.intensity_km_mol for m in along_x[:2])
        assert stretch > 0 and bend > 0, (partition, along_z, along_x)
        assert all(m.intensity_km_mol < 1e-6 * stretch
                   for m in along_z[:2]), (partition, along_z)
        assert all(m.intensity_km_mol < 1e-6 * bend
                   for m in along_x[2:]), (partition, along_x)
        for k in (2, 3):
            assert along_z[k].dmu_dq_e_per_amu12[2] * oxygens_z[k] < 0, \
                (partition, k, along_z[k], oxygens_z[k])
        moved = [m.charge_moved_e_per_amu12_ang for m in along_z]
        assert all(abs(q) < 1e-3 for q in moved[:2]), (partition, moved)
        assert max(abs(q) for q in moved[2:]) > 1e-3, (partition, moved)


def _a_bend_pair_and_two_stretches(modes):
    """The module's head: the two lowest modes a degenerate pair moving the
    oxygens in (x, y) alone, the two highest moving them along z alone."""
    assert len(modes) == 4, [m["frequency_cm1"] for m in modes]
    freqs = [m["frequency_cm1"] for m in modes]
    assert freqs == sorted(freqs)
    assert freqs[1] - freqs[0] < 0.01 * freqs[0], freqs
    assert freqs[2] > freqs[1], freqs
    for k, m in enumerate(modes):
        L = np.asarray(m["eigenvector_canonical"])
        along_z = float((L[:, 2] ** 2).sum() / (L ** 2).sum())
        assert (along_z < 0.01 if k < 2 else along_z > 0.99), (k, along_z)


def _states_its_masses_and_derived_values(d):
    """`engines/vibration.md` § 6.2, § 6.6, I3: the result states every
    atom's mass -- `chemistry.atomic_mass`'s, the table every deck's masses
    are stated from -- and its modes are weighted by those masses (each
    canonical vector `Σ m|L|² = 1` in them), each stated in one direction
    (§ 4.5's sign rule, on the held-first deck's run put back in the user
    order); each mode's derived values sit beside it -- which its reader
    took (:func:`_the_result`)."""
    from molbuilder.chemistry import atomic_mass
    from molbuilder.spectra.derived import DERIVED_MODE_KEYS
    from support.model_vibration import each_first_as_large_is_positive
    assert each_first_as_large_is_positive(
        [m["eigenvector_canonical"] for m in d["modes"]])
    eq = d["equilibrium"]
    # The elements are the structure's (schema 9, § 6.10, part 1); the masses
    # stay beside the geometry's energies, every atom's.
    assert eq["masses_amu"] == [atomic_mass(e)
                                for e in d["structure"]["elements"]], eq
    stated = np.asarray(eq["masses_amu"])[d["free_atom_idxs"]]
    for m in d["modes"]:
        assert all(k in m for k in DERIVED_MODE_KEYS), sorted(m)
        L = np.asarray(m["eigenvector_canonical"])
        assert abs(float((stated[:, None] * L * L).sum()) - 1.0) < 1e-6, m
        # each free atom's share of the motion, m |L|^2 over its sum -- the
        # sum 1 already, the masses the stated ones (`engines/vibration-record.md` § 3)
        assert m["motion_share"] == pytest.approx(
            (stated * (L * L).sum(axis=1)).tolist(), rel=1e-9, abs=1e-15)
    # FROM v15 the modes' thermal block too, at the record's temperature
    # among the modes' own (`engines/vibration-record.md` § 3).
    assert d["thermo"]["temperature_K"] in d["modes_thermal"]["temperature_k"]


def _relaxed_geometry(call):
    """Where the `relax` call in ``call`` ended, in the user order -- the run
    door's one read of a run's geometry (`runs.steps_of`)."""
    from molbuilder.runs import openable, run_of, steps_of
    return np.asarray(steps_of(run_of(call), Path(openable(call)[0]))
                      .last.positions, dtype=float)


def test_unticked_the_run_relaxes_first_and_measures_at_the_relaxed_geometry(
        real_co2_vibration, unticked):
    """The box unticked (the default `describe` writes): the one run's
    calls are the relaxation, then the force constants at the geometry it
    reached -- in the held-first order its deck states, written beside that
    deck by the run's own plan step -- then the optical calls, every mode's,
    each planned by the `fc` call's record step, the two stretches' run and
    the bends' left out; the modes come out
    in the user order with the reference forces within the stage's own
    tolerance (`engines/vibration-siesta-run.md` § 1–§ 3, `engines/vibration.md` § 5.5); the index
    lists every call with how it ended, the selection as asked and applied,
    and the finish; the relaxation record its step wrote is the one a
    viewer makes of the same output (`model/parse.md` § 4a, § 5b.1); the
    run sent its start, a milestone after the relaxation and after the force
    constants, each saying its phase's outcome, and its finish (`engines/vibration-siesta-run.md`
    § 7a, `run-reports.md` § 2.9); and
    `status` counts the run in its phases' words (`engines/vibration-siesta-run.md` § 7).  Launched
    again warm with every call done and the result written, a launch has
    nothing to run and says so, naming `--cold` (`engines/vibration-siesta-run.md` § 6).

    THE SILENT FAILURE: force constants taken at the input geometry rather
    than the one the relaxation reached -- a spectrum that looks right off
    its stationary point (§ 2.2: an unrelaxed structure is the one error
    that looks like a result) -- or a run that ends without reporting its
    phases; the module head's MUTATIONS name each."""
    from molbuilder.parse.fdf import fdf_key
    from molbuilder.runs import declared
    from molbuilder.siesta.vibration_phases import FC, OPTICAL, RELAX
    run = real_co2_vibration
    status, folder = _the_run(run)
    n = len(_OPTICAL_CALLS)
    left = n - len(_RUN_CALLS)
    # EVERY MODE PLANNED, THE BENDS LEFT OUT (`engines/vibration-raman.md` § 3): the run
    # finished with them, nothing to pick.
    assert status.detail == (
        f"relax done · fc done · optical {len(_RUN_CALLS)} of {n} done "
        f"({left} left out)"), status.detail
    calls = {(p["phase"], p["call"]): p for p in status.points}
    assert [k[0] for k in calls] == [RELAX, FC] + [OPTICAL] * n, list(calls)
    # the ordinary relaxation deck, from the same held-first copy: Broyden
    # to the kind's recommended 0.01 eV/A, the held carbon -- SIESTA's atom 1
    # after the sort -- constrained
    relax = _deck_of(run.call("freq", RELAX))
    assert _said(relax, "MD.TypeOfRun") == ["Broyden"]
    assert _said(relax, "MD.MaxForceTol")[:1] == ["0.01"]
    held = [["position", "1"]]
    assert relax[1][fdf_key("Geometry.Constraints")] == held
    # the force-constant deck: the oxygens SIESTA's atoms 2 and 3, the
    # carbon held; the run states the held-first order record, read by the
    # run door's reader (I5); and its coordinates are where the relaxation
    # ended, in that order (`engines/vibration-siesta-run.md` § 3)
    fc = _deck_of(run.call("freq", FC))
    assert (_said(fc, "MD.TypeOfRun"), _said(fc, "FC.First"),
            _said(fc, "FC.Last")) == (["FC"], ["2"], ["3"])
    assert fc[1][fdf_key("Geometry.Constraints")] == held
    assert declared(fc[2]).atom_order.to_dict() == CO2_HELD_FIRST
    relaxed = _relaxed_geometry(run.call("freq", RELAX))
    assert np.allclose(_deck_coordinates(fc),
                       relaxed[CO2_HELD_FIRST["sorted_to_original"]],
                       atol=1e-6)
    fc_file = fc[2].on_label(SIESTA_FC)
    assert fc_file is not None and fc_file.is_file(), \
        "the force-constant call must leave its .FC"
    # THE RUN DOOR ON THE RUN'S CALLS (`web/results.md` § 3a; `engines/vibration-siesta-run.md` § 1
    # and § 2): the force-constant call's deck is still its stage's -- the
    # coordinates its job wrote beside it are the run's own, never a change
    # -- so its report is the one prep wrote beside the phase's deck; an
    # optical call runs the deck prep wrote for its phase, `optical/`.
    # MUTATIONS THIS MUST FAIL AGAINST: the stage's deck read beside its own
    # folder, so the call's inlined coordinates read as a change (`current`
    # False, no report); the walk up to the prepared folder dropped, so an
    # optical call's prepared folder is not its phase's.
    from molbuilder.runs import run_of
    from molbuilder.siesta.vibration_phases import Call
    fc_run = fc[2]
    stage_dir = fc_run.place.root / fc_run.stage
    assert fc_run.current is True, fc_run.current
    assert (fc_run.report is not None
            and fc_run.report.parent == stage_dir / FC), fc_run.report
    f000 = run_of(folder / Call(OPTICAL, "f000").rel)
    assert f000.prepared == stage_dir / OPTICAL, f000.prepared
    assert f000.current is True, f000.current
    # A BEND'S CALL, LEFT OUT, read alone as the Results tab reads its
    # folder: *left out*, the kind's reason its detail (`running-a-job.md`
    # § 4.2; `runs-of-points.md` § 1.2, rule 9).
    from molbuilder.runs import state_of
    bend = state_of(run_of(folder / Call(OPTICAL, "f001").rel))
    assert (bend.state, bend.detail) == ("left out",
                                         "left out -- its mode is off"), bend
    # THE INDEX: every call, how it ended, the selection, the finish.
    index = _index_of(run)
    assert index["facts"]["phases"] == [RELAX, FC, OPTICAL]
    assert [(c["phase"], c["exit"]) for c in index["points"]] == \
        [(RELAX, 0), (FC, 0)] + [
            (OPTICAL, 0 if name in _RUN_CALLS else None)
            for name in _OPTICAL_CALLS], index["points"]
    assert [e["left_out"] for e in index["points"][2:]] == [
        None if name in _RUN_CALLS else "its mode is off"
        for name in _OPTICAL_CALLS], index["points"]
    assert index["pick_ended"] == {"how": "empty",
                                   "why": "its mode is off"}, index
    assert index["facts"]["selection"]["applied"] == _EVERY_MODE, \
        index["facts"]
    assert index["finish"]["ended"], index["finish"]
    # EVERY CALL'S START, its `.continued-from` as `status` reads it
    # (`execution/runs-of-points.md` § 1.2): the force constants from the
    # relaxation, each optical call from the force constants -- written by
    # its planner's step as it opened the call -- the relaxation none.
    # THE SILENT FAILURE: an optical call said to start from what prep
    # wrote, where it starts from the force constants' density.
    run0 = run.attempt("freq").relative_to(run.bundle).as_posix()
    starts = {p["call"]: p["started_from"] for p in status.points}
    assert starts == {RELAX: None, FC: f"{run0}/{RELAX}",
                      **{c: f"{run0}/{FC}" for c in _OPTICAL_CALLS}}, starts
    # the optical calls: the equilibrium, then each mode's two sides,
    # each a folder below the run's `optical/` holding the optical deck and
    # what SIESTA left (`vibration_phases.calls_of`, `Call.rel`)
    from molbuilder.siesta.vibration_phases import calls_of
    optical_calls = [c for c in calls_of(index) if c.phase == OPTICAL]
    assert [(c.mode, c.side) for c in optical_calls] == [(None, 0)] + [
        (m, side) for m in _EVERY_MODE for side in (1, -1)], optical_calls
    for c in optical_calls:
        optical = _deck_of(folder / c.rel)
        assert _said(optical, "OpticalCalculation") == [".true."], c
        assert (optical[2].on_label(SIESTA_EPSIMG) is not None) == (
            c.name in _RUN_CALLS), c
        # ...WHAT IS ITS OWN, NEVER THE PROGRAMS: it ran `optical/`'s
        # (`runs-of-points.md` § 1.2, *What a planned point's folder holds*).
        assert not list((folder / c.rel).glob("mb_*.pyz")), c
    # THE RUN REPORTED AS ONE RUN (`engines/vibration-siesta-run.md` § 7a, `run-reports.md` § 2.9):
    # its start; a milestone at each phase it went on after -- the relaxation,
    # the force constants; its finish.
    assert notified(run, "freq") == ["start", "milestone", "milestone", "finish"]
    # THE LAUNCH ENDS WITH THE RESULT: the record step wrote it (`engines/vibration-siesta-run.md`
    # § 3).
    d = _the_result(run)
    _common_assertions(d, optical=True)
    # THE MAGNITUDES, as `science/vibrational-optical-response.md` measured
    # them on this relaxed run at its 150 Ry mesh: the bend pair at 281
    # cm-1, the stretches at 1250 and 1312, and the stretch a field along z
    # sees, 215.3 km/mol under Hirshfeld.  THE SILENT FAILURE: a wrong unit
    # factor scaling every frequency or every intensity, the shape intact.
    from molbuilder.spectra.infrared import infrared_view
    from molbuilder.spectra.results import SpectraResults
    freqs = [m["frequency_cm1"] for m in d["modes"]]
    assert freqs == pytest.approx([281, 281, 1250, 1312], rel=0.01), freqs
    along_z = infrared_view(SpectraResults.from_dict(d), direction="z",
                            partition="hirshfeld").modes
    assert max(m.intensity_km_mol for m in along_z) == pytest.approx(
        215.3, rel=0.02), along_z
    # EACH MILESTONE SAYS ITS PHASE'S OUTCOME, from the record its step
    # wrote, and the run's count after it (`run-reports.md` § 2.9).
    after_relax, after_fc = told(run, "milestone", "freq")
    rec = index["points"][0]["facts"]["relaxation"]
    # THE RECORD ITS STEP WROTE IS THE VIEWER'S of the same output, beside
    # the job as in molbuilder: one conversion of the reading into frames
    # (`siesta_frames`, `model/parse.md` § 4a, § 5b.1), so the two count
    # the same steps and judge the same forces.
    # NAMED FROM THE CALCULATION'S FOLDER, as a run of it is
    # (`model/parse.md` § 5b.1; `job-system.md` § 5.4): written beside the
    # engine, which does not know the projects tree.
    from molbuilder.parse.contract import relaxation_of
    calc = run.bundle
    assert rec["source"] == (run.call("freq", RELAX).relative_to(calc)
                             / Path(rec["source"]).name).as_posix(), rec
    assert rec["said"].startswith(
        f"Relaxed on SIESTA in {Path(rec['source']).parent.as_posix()} "), rec
    assert relaxation_of(calc / rec["source"], source=rec["source"],
                         engine="siesta") == rec, rec
    assert after_relax.startswith(
        f"running (the relaxation "
        f"{'converged' if rec['converged'] else 'did not converge'} in "
        f"{rec['n_steps']} move"), after_relax
    assert f"(tol {rec['force_tolerance_ev_ang']:g}))" in after_relax, \
        after_relax
    assert "| the run: relax done · fc queued · optical: after fc |" \
        in after_relax, after_relax
    imaginary = sum(bool(m["has_imag"]) for m in d["modes"])
    assert after_fc.startswith(
        f"running (the force constants: {len(d['modes'])} modes, "
        + (f"{imaginary} imaginary" if imaginary else "none imaginary")), \
        after_fc
    stationary = {True: "a stationary point",
                  False: "not a stationary point"}[
                      d["relaxation"]["converged"]]
    assert (f"-- {stationary} at this level of theory; {n} optical calls "
            f"planned)") in after_fc, after_fc
    # ...ITS COUNT BEFORE THE FIRST PICK: every call planned, none done,
    # then what is to come, composed from the weights as they are now --
    # the equilibrium first (`execution/run-reports.md` § 2;
    # `engines/vibration-raman.md` § 3).
    assert (f"| the run: relax done · fc done · optical 0 of {n} done · "
            f"next the equilibrium · " in after_fc), after_fc
    # HOW IT WAS COMPUTED, the force-constant deck cited (§ 6.2): by its
    # sha256, every keyword and block as the engine read them but the
    # geometry, and each species' pseudopotential SIESTA opened beside it.
    from molbuilder.parse.fdf import GEOMETRY_KEYS
    from molbuilder.persist import sha256_of
    cited = d["config"]["deck"]
    assert (cited["name"], cited["sha256"]) == (
        fc[2].deck.name, sha256_of(fc[2].deck)), cited
    assert {fdf_key(k): v.split() for k, v in cited["keywords"].items()} \
        == {k: v for k, v in fc[0].items() if k not in GEOMETRY_KEYS}
    assert {fdf_key(k): [r.split() for r in rows]
            for k, rows in cited["blocks"].items()} \
        == {k: v for k, v in fc[1].items() if k not in GEOMETRY_KEYS}
    assert "kgrid_Monkhorst_Pack" in cited["blocks"], sorted(cited["blocks"])
    species = [r[2] for r in fc[1][fdf_key("ChemicalSpeciesLabel")]]
    assert cited["pseudopotentials"] == [
        {"species": s, "name": f"{s}.psml",
         "sha256": sha256_of(fc[2].deck.parent / f"{s}.psml")}
        for s in species], cited["pseudopotentials"]
    # ...each by the spelling the deck writes (vibration_deck: the run).
    assert cited["keywords"]["MD.TypeOfRun"] == "FC", cited["keywords"]
    # THE FORCE JUDGED IS THE FREE ATOMS' (§ 5.5, R5; the one rule both
    # routes judge by, `results.judged_force`): the largest component over
    # the free oxygens at the force-constant run's undisplaced step, as
    # SIESTA printed it -- the deck's held-first order, the free atoms last
    # -- beside the same over every atom, the held carbon's larger and never
    # judged.  THE SILENT FAILURE: every held vibration warned of a geometry
    # that is a correct constrained minimum, by the force that holds it.
    from molbuilder.constants import HARTREE_BOHR_EV_ANGSTROM_ASE
    from molbuilder.parse.engines.siesta_fc import reference_frame_of
    from molbuilder.parse.engines.siesta_reader import read_output
    printed = np.abs(np.asarray(reference_frame_of(
        read_output(fc_run.stdout).finish(),
        name=fc_run.stdout.name)["forces"], dtype=float))
    free_largest = printed[-len(d["free_atom_idxs"]):].max()
    assert (d["relaxation"]["max_force_eh_bohr"]
            * HARTREE_BOHR_EV_ANGSTROM_ASE) == pytest.approx(free_largest)
    assert (d["relaxation"]["max_force_all_atoms_eh_bohr"]
            * HARTREE_BOHR_EV_ANGSTROM_ASE) == pytest.approx(printed.max())
    assert free_largest < printed.max(), printed
    assert d["relaxation"]["converged"] is True
    assert d["relaxation"]["already_relaxed"] is False
    assert d["phase_relaxation"] == "complete"
    assert d["relaxation"]["enabled"] is True and d["relaxation"]["n_steps"] >= 1
    # the geometry in the file is the one the force constants were taken
    # at -- where the relaxation ended, in the user order
    assert np.allclose(d["structure"]["positions"], relaxed, atol=1e-5)

    # ...and summarize derives nothing: with one stage there is neither a
    # sweep to summarize nor a table across stages, the refusal naming both
    # (§ 5.9, I22; `engines/vibration-raman.md` § 3.1, item 7).
    said = unticked.said["summarize"]
    assert said.exit_code != 0 and "a sweep compares two or more" in \
        said.output and "no Refine Raman stage" in said.output, said.output
    # LAUNCHED AGAIN finished, the bends left out and no mode on left:
    # refused in the kind's words, and no run opened (`engines/vibration-siesta-run.md` § 6;
    # `engines/vibration-raman.md` § 3; `runs-of-points.md` § 1.2, rule 10).
    said = unticked.said["launch freq again"]
    assert said.exit_code != 0 and (
        "nothing to run -- no mode on is left to run: raise a weight in "
        "01_freq/raman-order") in " ".join(said.output.split()), said.output
    assert not unticked.attempt("freq", 1).exists(), (
        "a refused launch opened a run")


def test_a_mode_raised_after_the_run_finished_makes_its_next_step_a_launch_again(
        real_co2_vibration, tmp_path_factory):
    """`engines/vibration-raman.md` § 3.1, item 5; `runs-of-points.md`
    § 1.2, *The kind's pick*, rule 10; `job-system.md`, *The next step*:
    the shared run finished, its bends left out -- off by its *Raman for*
    -- and the person then writes ``1 2`` into the stage's ``raman-order``,
    mode 1, a bend, put ahead.  `jobset status` names the stage's next step
    a launch again, in the kind's words: the call it will run next, mode
    1's, with its weight, and the one mode on left.  On a copy
    (`support.real_runs.copy_of`), the file written as a person writes it.
    THE SILENT FAILURE: a run with a mode raised read as finished, its next
    step nothing, the raised mode never run."""

    def raised(copy):
        (copy.attempt("freq").parent / "raman-order").write_text(
            "1 2\n", encoding="utf-8")
        with road_at(copy.tree.parent, tmp_path_factory):
            typed(copy, "status", "status")
    copy = copy_of(real_co2_vibration, "mode-1-raised", raised)
    said = copy.said["status"]
    assert said.exit_code == 0, said.output
    steps = said.output.split("each group, and what is next:\n", 1)[1]
    line = next(ln for ln in steps.splitlines() if "freq" in ln)
    assert "finished: freq -- launch it again: " in line, steps
    assert "next mode 1 (" in line and "(weight 2)" in line \
        and "1 mode on left" in line, line
    assert "launch task --stage freq" in steps, steps


@makes_a_real_run("module", "molbuilder-siesta")
def taken_over_from_an_older_record(real_co2_vibration, tmp_path_factory):
    """The shared run launched again, on a copy
    (`support.real_runs.copy_of`) whose run-0 index holds its `relax`
    call's record as molbuilder 2.119.0 wrote it -- ``run_state`` its
    output's own ending, no ``file_ending``, as `test_reading_by_key`'s
    row makes a result's -- and mode 1, a bend, raised in the stage's
    ``raman-order`` as a person writes it, so the launch has a call to run:
    run-1 takes the `relax` call over, its record with it, runs mode 1's
    two sides and writes its result."""
    import json
    from molbuilder.runfiles import ROLE_POINTS

    def older_and_raised(copy):
        index = next(copy.attempt("freq").glob(f"*{ROLE_POINTS}"))
        d = json.loads(index.read_text(encoding="utf-8"))
        rec = next(p for p in d["points"]
                   if p["rel"] == "relax")["facts"]["relaxation"]
        rec["run_state"] = rec.pop("file_ending")
        index.write_text(json.dumps(d), encoding="utf-8")
        (copy.attempt("freq").parent / "raman-order").write_text(
            "1 2\n", encoding="utf-8")
        with road_at(copy.tree.parent, tmp_path_factory):
            taken(copy, "launch freq again", "launch", "task", "--stage",
                  "freq", "--mode", "direct", "--foreground", "--yes")
    return copy_of(real_co2_vibration, "an-older-relaxation-record",
                   older_and_raised)


def test_a_relaxation_taken_over_from_an_older_record_is_written_as_today(
        taken_over_from_an_older_record):
    """`execution/job-contracts.md` § 6.1b, *Writing stays strict* -- "A
    writer writes the current version whole"; `model/parse.md` § 5b.1: a
    run whose `relax` call it took over from a
    run whose index holds that call's record in 2.119.0's shape writes its
    result with the record in today's -- the older record's ending its
    ``file_ending``, no ``run_state`` -- read with no older record's note
    (`parse.contract.ending_stated`, the record's one row's reading).
    THE SILENT FAILURE: every read of a new result saying an older
    record's note, the record copied in as the older run wrote it."""
    import json
    import warnings
    from molbuilder.runfiles import ROLE_POINTS, ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.sidecars.spectra import parse_spectra_json
    run = taken_over_from_an_older_record
    index = next(run.attempt("freq").glob(f"*{ROLE_POINTS}"))
    older = next(p for p in json.loads(index.read_text(encoding="utf-8"))[
        "points"] if p["rel"] == "relax")["facts"]["relaxation"]
    result = on_label_at(run.attempt("freq", 1), ROLE_SPECTRA)
    record = json.loads(result.read_text(encoding="utf-8"))[
        "relaxation"]["record"]
    assert (record.get("file_ending"), "run_state" in record) == (
        older["run_state"], False), record
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parse_spectra_json(result)
    notes = [str(w.message) for w in caught]
    assert not [n for n in notes if "read as its file_ending" in n], notes


def _prepared_again_by_another_release(copy, fc) -> str:
    """The stage's optical deck as a later prep of the launched stage
    writes it -- the same calculation (`job-request.md` § 5: a prep that
    changes what it computes is refused), stamped by another release (its
    PROVENANCE ``generator-version``).  Returns the deck as the run's copy
    holds it, the stage's before.  The suite runs one release, so the
    stamp is put here -- the need: only a stage written again while the
    run goes shows where the run's calls take their files from."""
    import re
    stage_deck = copy.attempt("freq").parent / "optical" / fc.deck.name
    was = stage_deck.read_text()
    now = re.sub(r"(#\s+generator-version\s+)\S+", r"\g<1>2.77.99", was)
    assert now != was, "the stage's optical deck states no release"
    stage_deck.write_text(now)
    return was


@makes_a_real_run("module", "molbuilder-siesta")
def prepared_again_while_it_goes(real_co2_vibration, tmp_path_factory):
    """THE STAGE PREPARED AGAIN WHILE ITS RUN GOES (`engines/vibration-siesta-run.md`
    § 2, *A run keeps its files*): a copy of the shared run's
    calculation (`support.real_runs.copy_of`), `freq` launched again cold in
    the background, as a person launches it (`jobset launch`) -- run-1
    relaxes, takes its force constants anew, and its job writes its own
    result; once run-1 is opened with its own copy of the
    optical phase's files, and before its force constants have ended, the
    stage's optical deck written again as a later prep of another release
    writes it (:func:`_prepared_again_by_another_release`).  Then, once
    its result holds every optical call done and while the next one runs,
    `jobset consolidate` typed, and typed again with `--force`; run-1's
    two result files hashed before and after the first (``kept``), its
    lock's job (``keeper``); the launch let end.  ``said["was"]``, the
    deck before -- the run's own copy."""
    from molbuilder import run_plugins
    from molbuilder.persist import sha256_of
    from molbuilder.runfiles import ROLE_OPTICAL, ROLE_SPECTRA
    from molbuilder.runs import on_label_at, run_of
    from molbuilder.siesta.vibration_phases import FC, OPTICAL
    from support.road import until

    def prepared_meanwhile(c):
        with road_at(c.tree.parent, tmp_path_factory):
            fc = run_of(c.call("freq", FC))
            run1 = c.attempt("freq", 1)
            taken(c, "launch freq cold", "launch", "task", "--stage", "freq",
                  "--mode", "direct", "--yes", "--cold")

            def opened_with_its_copy():
                # RUN-1 OPENED: its copy of the optical phase's files, and
                # its index listing its calls.
                if not (run1 / OPTICAL / fc.deck.name).is_file():
                    return False
                try:
                    return _index_of(c, "freq", 1)
                except AssertionError:
                    return False
            until(opened_with_its_copy, within=600,
                  what="run-1 opened with its optical copy")
            c.said["was"] = _prepared_again_by_another_release(c, fc)
            # THE PREMISE: the prep landed before the force constants'
            # record step planned the calls -- by the run's own index.
            assert not any(
                r["phase"] == FC and r.get("ended")
                for r in _index_of(c, "freq", 1)["points"]), (
                "run-1's force constants ended before the prep landed")

            def its_result_holds_each_call_done():
                done = {p["rel"] for p in stage_status(c.bundle, "freq").points
                        if p["phase"] == OPTICAL and p["done"]}
                return bool(done) and done == set(_spectra_held(run1))
            until(its_result_holds_each_call_done, within=900,
                  what="an optical call of run-1 in its result")

            def result_files():
                return [sha256_of(on_label_at(run1, role))
                        for role in (ROLE_SPECTRA, ROLE_OPTICAL)]
            c.keeper, before = run_plugins.keeper(run1), result_files()
            typed(c, "consolidate while it goes", "consolidate", "--stage",
                  "freq")
            c.kept = before, result_files()
            typed(c, "consolidate forced", "consolidate", "--stage", "freq",
                  "--force")
            assert stage_status(c.bundle, "freq").state == "running", (
                "run-1 ended before the rebuilds were asked for")
            until(lambda: stage_status(c.bundle, "freq").state in (
                "finished", "failed"), within=1800, what="run-1 ended")
    return copy_of(real_co2_vibration, "prepared-again-meanwhile",
                   prepared_meanwhile)


def test_the_optical_calls_are_filled_from_the_runs_own_copy(
        prepared_again_while_it_goes):
    """`engines/vibration-siesta-run.md` § 2, *A run keeps its files*: the
    force constants' record step opens each optical call from the run's own
    copy of the optical phase's files, never from the stage, which a later
    prep may have written again.  The stage's optical deck written again
    while run-1 goes, before its force constants' record step plans the
    calls (:func:`prepared_again_while_it_goes`): the run ends finished,
    and every optical call it opened holds the run's copy of the deck,
    never the stage's new one.  THE SILENT FAILURE (to 2.77.20): the calls
    were filled from the stage, so a prep while the run was queued gave its
    later calls another release's files."""
    from molbuilder.runs import run_of
    from molbuilder.siesta.vibration_phases import FC, OPTICAL
    copy = prepared_again_while_it_goes
    assert stage_status(copy.bundle, "freq").state == "finished"
    deck = run_of(copy.call("freq", FC, 1)).deck.name
    calls = sorted((copy.attempt("freq", 1) / OPTICAL).glob("f*"))
    assert calls, "the record step planned no optical call"
    for call in calls:
        assert (call / deck).read_text() == copy.said["was"], call.name


def test_a_prep_while_the_run_goes_never_reaches_its_optical_calls(
        prepared_again_while_it_goes):
    """`engines/vibration-siesta-run.md` § 2, *A run keeps its files* (the
    user, 2026-11-21): the run holds its own copy of the optical phase's files,
    so a prep of the stage while the run goes reaches nothing of it.  The
    stage's optical deck written again while run-1 goes
    (:func:`prepared_again_while_it_goes`), and the run's result written by
    its job as its calls end: the data file's settings state the deck
    the run's own copy holds, never the stage's new one.  THE SILENT
    FAILURE (to 2.77.20): the result's writer read the stage's optical deck, so a
    prep while the run was queued changed what its result says it ran
    with."""
    from molbuilder.runfiles import ROLE_OPTICAL
    from molbuilder.runs import on_label_at
    from molbuilder.spectra.optical_data import read_optical_data
    copy = prepared_again_while_it_goes
    assert stage_status(copy.bundle, "freq").state == "finished"
    data = read_optical_data(on_label_at(copy.attempt("freq", 1),
                                         ROLE_OPTICAL))
    assert data["settings"]["deck_text"] == copy.said["was"]


def test_a_rebuild_beside_a_running_job_stops_and_names_it_unless_forced(
        prepared_again_while_it_goes):
    """A rebuild beside a running job must stop and name it, or two writers
    lose a call's spectrum (`execution/monitor-plugins.md` § 6).  `jobset
    consolidate` typed while run-1 goes (:func:`prepared_again_while_it_goes`)
    exits 1, naming the job that keeps the run and the line that rebuilds all
    the same, and changes neither result file; with `--force` it rebuilds;
    and the run, its job going on after both, ends with the spectrum of every
    optical call it computed.  *Break:* `materialize.consolidate` not asking
    the lock; the plugin adding its newest call to what it last wrote, not
    to what the file lacks."""
    from molbuilder.siesta.vibration_phases import OPTICAL
    copy = prepared_again_while_it_goes
    stopped = copy.said["consolidate while it goes"]
    assert stopped.exit_code == 1, stopped.output
    words = " ".join(stopped.output.split())
    assert f"job {copy.keeper['job']} " in words and "--force" in words, words
    before, after = copy.kept
    assert before == after
    forced = copy.said["consolidate forced"]
    assert forced.exit_code == 0, forced.output
    assert set(_spectra_held(copy.attempt("freq", 1))) == {
        f"{OPTICAL}/{name}" for name in _RUN_CALLS}


#: THE 18O ATOM'S MASS, amu (NIST, *Atomic Weights and Isotopic
#: Compositions*): the person's number, as `with_masses` takes it.
M_18O = 17.99915961286


def test_co2s_oxygens_at_18o_divide_every_frequency_by_one_root(
        real_co2_vibration):
    """science `normal-modes.md` § 3.2a consequence 3, `engines/vibration.md`
    § 4.5, § 6.6, `engines/vibration-record.md` § 6: SCIENCE, end to end.  The road's CO2, its
    carbon held and listed last, so its deck is a held-first cycle of the
    user order (its free oxygens in the same order in both, `engines/
    vibration.md` § 5.2): its result reads -- its modes are the stored
    block's at its masses -- and both free oxygens at 18O, every free atom's
    mass times one factor ``s``, give every mode at ``1/sqrt(s)`` of the
    result's frequency, its pattern over the same root, the two turns about
    the carbon still removed.  THE SILENT FAILURES: an index-space mix-up --
    the masses given by the user's index set on the engine's rows, which
    the O O C listing makes another atom's (the held carbon first there),
    one oxygen then left at 16 and every frequency off the one root; and a
    block stored in another unit than its modes' -- SIESTA's eV/A^2 -- which
    the check on read catches, the result then refused before any mass is
    given."""
    from molbuilder.postprocess import vibration
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    d = _the_result(real_co2_vibration)
    assert np.asarray(d["hessian_eh_per_bohr2"]).shape == (2, 3, 2, 3)
    _status, folder = _the_run(real_co2_vibration)
    v = vibration(on_label_at(folder, ROLE_SPECTRA))
    m_o = float(v.masses_amu[0])
    iso = v.with_masses({0: M_18O, 1: M_18O})
    root = math.sqrt(M_18O / m_o)
    assert len(iso.modes) == len(v.modes) == 4
    for m, m0 in zip(iso.modes, v.modes):
        assert m.frequency_cm1 == pytest.approx(m0.frequency_cm1 / root,
                                                rel=1e-9)
    # the stretches, along z alone, keep their pattern over the root (a
    # degenerate bend pair may turn within itself)
    for k in (2, 3):
        a = iso.modes[k].eigenvector_canonical_per_amu12
        b = v.modes[k].eigenvector_canonical_per_amu12 / root
        assert min(np.abs(a - b).max(), np.abs(a + b).max()) < 1e-9


@makes_a_real_run("module", "molbuilder-siesta")
def periodic_h2(tmp_path_factory):
    """This module's periodic vibration: a tilted H2 in a cell repeating
    along z (`support.real_runs.periodic_vibration`), about 20 s here."""
    from support.real_runs import periodic_vibration
    return periodic_vibration(tmp_path_factory)


def test_a_periodic_vibration_reads_and_takes_other_masses(periodic_h2):
    """`engines/vibration.md` § 6.6, `engines/vibration-record.md` § 6, science `normal-modes.md`
    § 3.1a, § 3.2a: SCIENCE, end to end.  A vibration computed in a cell
    that repeats along z, nothing held: its result reads -- the check on
    read run with the axes the engine computed on and the box (the three
    slides and the turn about z removed, its two modes the block's) -- and
    both atoms deuterium, one factor on every free atom, give both modes at
    ``1/sqrt(s)`` of the result's.  THE SILENT FAILURE: a cell's axes taken
    for a free molecule's -- the turns about x and y removed as well -- on
    the reader's side or `with_masses`'; a periodic result then refused, or
    its isotopologue's frequencies those of another molecule."""
    from molbuilder.postprocess import vibration
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.sidecars.spectra import parse_spectra_json
    path = on_label_at(periodic_h2.attempt("freq"), ROLE_SPECTRA)
    got = parse_spectra_json(path)
    assert got.removed_motions["count"] == 4
    assert len(got.modes) == 2
    v = vibration(path)
    assert v.engine_axis_kinds == ("isolated", "isolated", "periodic")
    m_h = float(v.masses_amu[0])
    iso = v.with_masses({0: M_D, 1: M_D})
    assert len(iso.modes) == 2
    for m, m0 in zip(iso.modes, v.modes):
        assert m.frequency_cm1 == pytest.approx(
            m0.frequency_cm1 / math.sqrt(M_D / m_h), rel=1e-9)


def test_every_folder_of_the_run_reads_back_as_its_run_and_call(
        real_co2_vibration):
    """`execution/runs-of-points.md` § 2.4: the folder grammar's two halves
    are inverses -- of every call's folder the run's places compose
    (`calcdirs.RunPlace`), a planned optical call's below its container
    too, the folder door (`calcdirs.where`) reads back the same run and the
    same call, and the walk's name for it, from the stage's folder, is that
    folder.  THE SILENT FAILURE: launch or the planner composing a call's
    folder one way while its report steps, finding their call by `where`,
    read another -- the run's index never stamped, the run silent."""
    from molbuilder import calcdirs
    from molbuilder.siesta.vibration_phases import FC, OPTICAL, RELAX, Call
    run = real_co2_vibration
    folder = run.attempt("freq")
    rels = [e["rel"] for e in _index_of(run)["points"]]
    assert rels == [Call(RELAX, RELAX).rel, Call(FC, FC).rel] + [
        Call(OPTICAL, name).rel for name in _OPTICAL_CALLS], rels
    place = calcdirs.RunPlace.of(folder)
    for rel in rels:
        at = place.point(rel)
        w = calcdirs.where(at)
        assert (w.what, w.point, w.run_folder) == (
            calcdirs.POINT, rel, folder.resolve()), (rel, w)
        assert (place.stage_dir / place.walked(rel)).resolve() == at.resolve()


def test_an_optical_calls_monitor_says_where_its_run_is(real_co2_vibration):
    """`execution/run-reports.md` § 2.8: the reading pass says SIESTA's
    optical calculation underway from its opening line -- read by the
    output's parts table -- until the run ends; a member monitor of an
    optical call says its run's count and its own call from the run's
    index, the pace of the phase's finished calls and the calls left, and
    the run's clock from its first call beside the call's own.

    THE SILENT FAILURE (the user's Raman run on Sol, 2026-10-28): two hours
    into SIESTA's optical calculation the card said *periodic SCF iteration
    6 … 5.43 s/iter … elapsed 2h* -- a converged SCF as the row in flight,
    the call's clock unnamed as the run's, nothing of the 121 calls.  Only a
    real optical call's output carries the part's opening line, and only a
    real run's index its calls' starts and ends."""
    import time
    from molbuilder.jobset.naming import stage_home
    from molbuilder.monitor import WatchedRun
    from molbuilder.parse.engines.siesta_grammar import output_part
    from molbuilder.parse.engines.siesta_reader import SiestaReader
    from molbuilder.runfiles import find
    from molbuilder.siesta import vibration_phases as vp
    from molbuilder.task import of as task_of
    from molbuilder.runrecord import stamp_time
    run = real_co2_vibration
    task = task_of(run.bundle)
    folder = run.attempt("freq")
    # THE RUN'S OWN CALLS, from its index; the second optical call that
    # ran -- the first mode on's +δQ.
    index = _index_of(run)
    optical = [c for c in vp.calls_of(index) if c.phase == vp.OPTICAL
               and c.name in _RUN_CALLS]
    call = folder / optical[1].rel
    (out, _rf), = find(call, task.label, role=".out")
    # THE READING PASS, fed the output as the monitor's wakes feed it: the
    # SCF speaks until the part's opening line -- found by the grammar's
    # own declaration -- the part from it, and no part once the run ends.
    begins = output_part("optical").begins
    lines = out.read_text(encoding="utf-8", errors="replace").split("\n")
    at = next(i for i, ln in enumerate(lines) if begins in ln.lower())
    reader = SiestaReader()
    for ln in lines[:at]:
        reader.feed(ln)
    before = reader.now()
    assert before.get("part") is None, before.get("part")
    assert "SCF iteration" in (before.get("doing") or ""), before.get("doing")
    reader.feed(lines[at])
    during = reader.now()
    assert during.get("part") == "optical", during.get("part")
    assert during.get("doing") == ("SIESTA's optical calculation -- it "
                                   "prints nothing until it ends"), during
    for ln in lines[at + 1:]:
        reader.feed(ln)
    assert reader.now().get("part") is None, reader.now().get("part")
    # THE MEMBER MONITOR, as the call's run script starts it -- the run's
    # folder found by its folder's record -- read once the call has ended.
    names = stage_home(run.bundle, task, "freq").names
    watched = WatchedRun(names=names, directory=call, launched_in=folder)
    now = time.time()
    st = watched.read(now - 1.0, now)
    text = st.as_text()
    n, ran = len(_OPTICAL_CALLS), len(_RUN_CALLS)
    assert st.run_words and (f"optical {ran} of {n} done ({n - ran} left "
                             f"out)") in st.run_words, text
    assert st.call_words and st.call_words.startswith(
        f"mode {_ON_MODES[0]} "), text
    assert "SIESTA's optical calculation" not in text, text
    assert (st.units_done, st.units_left) == (ran, 0), text
    assert st.unit_s is not None and st.unit_s > 0, text
    assert "each optical call takes " in text, text
    assert st.call_elapsed_s is not None and "this call" in text, text
    # THE RUN'S CLOCK, from its first call's start in its index.
    from molbuilder.runpoints import rows_of
    rows = rows_of(index, folder)
    first = min(stamp_time(r["started"]).timestamp() for r in rows
                if r.get("started"))
    assert abs(st.elapsed_s - (now - first)) < 1.0, (st.elapsed_s, now - first)


@pytest.mark.parametrize("cited", ["the stage's folder", "its run",
                                   "its relax call"])
def test_a_vibration_cited_as_a_junction_is_refused_by_its_kind(
        real_co2_vibration, cited):
    """A vibration's stage, run or `relax` call cited as a junction must be
    refused as not an optimization's run, its kind named -- or a
    vibration's relaxation is composed as a junction
    (`engines/transport.md` § 3.1).  The refusal says the whole condition
    -- an optimization's run, or a pair: a frame set, several geometries of
    the junction in one pair, among them -- and nothing of how a frame set
    is made, which is its maker's (the user, 2026-11-26: transport says
    only what it accepts; on Sol, 2026-10-28: the extension's frame-set
    chooser, given a vibration's stage folder, named one way only)."""
    from molbuilder.siesta.vibration_phases import RELAX
    from molbuilder.transport.compose import ComposeError, classify_citation
    run = real_co2_vibration.attempt("freq", 0)
    folder = {"the stage's folder": run.parent, "its run": run,
              "its relax call": real_co2_vibration.call("freq", RELAX)}[cited]
    with pytest.raises(ComposeError) as got:
        classify_citation(folder)
    said = " ".join(str(got.value).split())
    assert "is not an optimization's run" in said, said
    assert "a folder of a vibration" in said, said
    assert ("a citation is an optimization's run of molbuilder's own that "
            "has finished") in said, said
    assert "or a frame set: several geometries of the junction" in said, said
    assert "Write frame set" not in said, said


def test_the_optical_calls_are_one_data_file_the_result_cites(
        real_co2_vibration):
    """THE RAMAN PHASE'S RECORD (`engines/vibration-siesta-run.md` § 8, `engines/vibration.md` § 6.2):
    the shared run's optical calls -- the reference geometry, then each
    mode's two sides, the bends' left out -- in one data file at the run's
    root that the index and the result agree with
    (:func:`_the_optical_record`), each computed in this run; the light
    along the optical deck's `Optical.Vector`; the selection as asked and applied; and each frame at
    the geometry the displacement rule gives (`engines/vibration-siesta-run.md` § 3): the reference
    the result's own, in the user order, and each side the reference moved
    by ±δQ along the mode's vector -- zero on the held carbon -- its
    largest atom's move `δ`, the force constants' step.

    MUTATIONS THIS MUST FAIL AGAINST: a frame's geometry left in the deck's
    held-first order (the carbon's row then moves); a frame's spectrum from
    another call's file; the result citing the data file as the force
    constants' record step wrote it, before the optical calls ran (its
    sha256 and no frame computed yet)."""
    from molbuilder.parse.fdf import fdf_key
    run = real_co2_vibration
    d, data, calls = _the_optical_record(
        run, computed_in=dict.fromkeys(_RUN_CALLS, "01_freq/run-0"))
    assert data["settings"]["selection"]["applied"] == _EVERY_MODE
    optical = _deck_of(run.attempt("freq") / calls[0].rel)
    vector = optical[1][fdf_key("Optical.Vector")]
    assert data["settings"]["direction"] == [float(x) for x in vector[0][:3]]
    reference, *sides = data["frames"]
    r0 = np.asarray(reference["position_ang"])
    assert np.allclose(r0, d["structure"]["positions"], atol=1e-5)
    delta = d["engine_metadata"]["fc_displacement_ang"]
    assert [f["mode"] for f in sides] == [m for m in _EVERY_MODE
                                          for _side in (1, -1)], sides
    for f in sides:
        if f["mode"] not in _ON_MODES:
            continue
        mode = d["modes"][f["mode"] - 1]
        assert f["frequency_cm1"] == mode["frequency_cm1"], (f, mode)
        vec = np.zeros_like(r0)
        vec[d["free_atom_idxs"]] = np.asarray(mode["eigenvector_canonical"])
        move = np.asarray(f["position_ang"]) - r0
        assert np.allclose(move, f["side"] * f["dq_amu12_ang"] * vec,
                           atol=1e-5), (f["mode"], f["side"], move)
        assert np.linalg.norm(move, axis=1).max() == pytest.approx(
            delta, abs=1e-5), move
    # THE RAMAN STEP STATED (`engines/vibration-siesta-run.md` § 8, `engines/vibration.md` § 6.2): the run's, as set --
    # the force-constant displacement -- and the one step of the difference
    # its `.FC` header's.
    assert d["optical"]["step"] == {"rule": "force_constant_step",
                                    "zero_point_fraction": None}, d["optical"]
    assert d["raman_fd_step_ang"] == pytest.approx(delta)


def test_half_a_zero_point_amplitude_pushes_each_frame_as_stated(
        by_half_its_zero_point_amplitude, tmp_path, monkeypatch):
    """THE ZERO-POINT STEP TAKEN AS STATED (`engines/vibration-siesta-run.md`
    § 3 and § 8, `engines/vibration-raman.md` § 2; the user, 2026-11-22 and 2026-11-29): under *half of
    each mode's zero-point amplitude* the stretch's two optical frames lie at
    the result's geometry moved by dQ = Q_zp / 2 at the mode's own
    frequency -- read back from the frames' positions by the mass-weighted
    projection (`vibration.coordinate_of`) -- the result states the rule and
    its fraction, and no one step of a difference; the optical calls' file
    states the same; the view says the step in its words and how far each
    frame pushed the most-moving atom, half its zero-point move; the run's
    Methods paragraph says the step, and the view exported at the laser
    (`jobset export`) reads back with it.

    THE SILENT FAILURES: the frames pushed by the force-constant step while
    the result states the zero-point one, or the derivative divided by
    another step than the frames took; the step stated nowhere a reader
    looks."""
    from molbuilder.oscillator import zero_point_amplitude_amu12_ang
    from molbuilder.runfiles import ROLE_OPTICAL, ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.spectra.optical_data import read_optical_data
    from molbuilder.spectra.raman import raman_view_of
    from molbuilder.vibration import coordinate_of, largest_move
    run = by_half_its_zero_point_amplitude
    folder = run.attempt("freq")
    result = parse_spectra_json(on_label_at(folder, ROLE_SPECTRA))
    step = {"rule": "zero_point_fraction", "zero_point_fraction": 0.5}
    assert result.optical["step"] == step, result.optical
    assert result.raman_fd_step_ang is None
    data = read_optical_data(on_label_at(folder, ROLE_OPTICAL))
    assert data["settings"]["step"] == step, data["settings"]
    (mode,) = result.modes
    rows = np.zeros((result.n_atoms_total, 3))
    rows[result.free_atom_idxs] = np.asarray(mode.eigenvector_canonical)
    q_half = 0.5 * zero_point_amplitude_amu12_ang(mode.frequency_cm1)
    reference, *sides = data["frames"]
    r0 = np.asarray(reference["position_ang"])
    assert [f["side"] for f in sides] == [1, -1], sides
    for f in sides:
        moved = coordinate_of(rows, result.equilibrium_masses_amu,
                              np.asarray(f["position_ang"]) - r0)
        assert moved == pytest.approx(f["side"] * q_half, rel=2e-3), (f, q_half)
        assert f["dq_amu12_ang"] == pytest.approx(q_half, rel=1e-9), f
    view = raman_view_of(on_label_at(folder, ROLE_SPECTRA),
                         laser_nm=633.0, states={},
                         run_state=None).to_wire()
    assert (view["step"], view["step_words"]) == (
        step, "half of each mode's zero-point amplitude"), view
    assert view["modes"][0]["largest_move_ang"] == pytest.approx(
        q_half * largest_move(mode.eigenvector_canonical), rel=1e-9), view
    # THE RUN'S METHODS PARAGRAPH says the step, in its one wording.
    assert ("along each mode computed, pushed by half of each mode's "
            "zero-point amplitude.") in result.methods_text, \
        result.methods_text
    assert "left out" not in result.methods_text, result.methods_text
    # THE VIEW EXPORTED AT THE LASER (`jobset export`), read back by its
    # reader: the step the frames were pushed by, its rule and fraction.
    from conftest import point_the_one_door_at
    from molbuilder.postprocess import read_raman_data
    from molbuilder.task import of as task_of
    from support.road import jobset
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    label = task_of(run.bundle).label
    said = jobset("export", "--bundle", run.bundle, "--format", "netcdf",
                  "--to", tmp_path, "--laser-nm", 633.0)
    assert said.exit_code == 0, said.output
    data = read_raman_data(tmp_path / f"{label}.vibration-netcdf"
                           / f"{label}.raman.nc")
    assert (data["step"], data["step_words"]) == (
        step, view["step_words"]), data


def test_the_zero_point_runs_page_names_its_step_in_one_wording(
        by_half_its_zero_point_amplitude, page, monkeypatch):
    """THE ZERO-POINT RUN'S STEP ON ITS PAGE (`web/spectra.md` § 3.3): the
    run summary's Raman line names the route and the step in its one
    wording, as the load door serves it (`raman_step_words`), before a
    laser -- asking for one -- and after; the ‡ note says the same step,
    and the Methods paragraph says it with the view's sentence.  THE
    SILENT FAILURES: a delta the zero-point run never pushed by, or a
    number made of nothing, said beside its Raman; the step written two
    ways."""
    from conftest import point_the_one_door_at
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.live_server import serve
    from support.pages import summary_said
    from support.sidebar import result_picked, results_on
    run = by_half_its_zero_point_amplitude
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    attempt = run.attempt("freq")

    def summary():
        return summary_said(page, "Raman")

    route = "SIESTA's optical calculation at ±δQ along each mode computed"
    with serve() as base:
        results_on(page, base, attempt)
        result_picked(page, on_label_at(attempt, ROLE_SPECTRA))
        page.wait_for_selector("#modes-tbody tr", state="attached",
                               timeout=30000)
        step = "half of each mode's zero-point amplitude"
        assert summary() == (f"{route}, pushed by {step} — type the laser's "
                             f"wavelength — the strength depends on it"), \
            summary()
        page.fill("#raman-laser", str(int(_LASER_NM)))
        page.click("#view-update")
        page.wait_for_function(
            "() => document.getElementById('raman-col-head').textContent"
            "  === 'Raman strength‡ (Å⁴/amu)'", timeout=20000)
        assert summary().startswith(
            f"{route}, pushed by {step}; at 633 nm, broadened to "), summary()
        assert f"with the atoms pushed slightly each way — by {step} — " in \
            page.inner_text("#note-raman"), page.inner_text("#note-raman")


#: The laser a Raman view is asked at, nm -- a helium-neon's.
_LASER_NM = 633.0


def _stretches(d):
    """The two stretches on by how their oxygens move along z, the
    molecule's axis: ``(apart, together)`` -- the mode whose oxygens move in
    opposite directions, both bonds lengthening at once, and the one whose
    oxygens move the same way, one bond lengthening as the other shortens."""
    by = {}
    for m in _ON_MODES:
        oxygens = np.asarray(d["modes"][m - 1]["eigenvector_canonical"])
        by["apart" if oxygens[0][2] * oxygens[1][2] < 0 else "together"] = m
    return by["apart"], by["together"]


def test_the_raman_at_a_laser_holds_co2s_symmetry_and_exports_whole(
        real_co2_vibration, web_client, monkeypatch, tmp_path):
    """THE RAMAN AT A LASER (`engines/vibration-raman.md` § 2 and § 6.1):
    the load door's view of the shared run at 633 nm, broadened to the run's
    own width -- **CO2's symmetry**: the held carbon is the molecule's centre
    of inversion, so the polarizability is the same at +dQ and -dQ of the
    antisymmetric stretch and its strength is ~0, against the
    symmetric one, a band; the script's door
    (`postprocess.raman_view`) gives the same view, from the result, the
    run's folder or the result's data file.  **The export at that
    laser** through `jobset export`, NetCDF and CSV: the run's two data
    files byte for byte and the view composed now, read back through
    `postprocess.read_raman_data` and `xarray` equal to the door's, citing
    the result and the optical calls' data file by their sha256; nothing is
    written into the calculation.  **The share is the person's** (`engines/vibration.md` § 6.6):
    the view and the export at a hundredth of the strongest, the together
    stretch -- 5.1e-3 of the other -- inactive, the file and the CSV stating
    the share, the script's view at it the door's; the free atoms' infrared
    marked at it too, the symmetric stretch inactive; a share
    named with no laser refused in the export's words.

    MUTATIONS THIS MUST FAIL AGAINST: a mode's derivative taken from
    another mode's side (the together stretch then reads a band); an export
    holding a number the page does not show; the view's file leaving a
    mode's field, its direction or its spin channels otherwise than the
    view states them; a view citing a file by a checksum that is not its
    bytes'; an export writing into the calculation's folder; a share asked
    and the verdicts taken at the default, or a file not saying its share."""
    import csv
    import xarray
    from conftest import point_the_one_door_at
    from molbuilder.persist import sha256_of
    from molbuilder.postprocess import raman_view as script_view
    from molbuilder.postprocess import read_raman_data
    from molbuilder.runfiles import ROLE_OPTICAL, ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.spectra.activity import CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU
    from molbuilder.task import of as task_of
    from support.pages import spectra_served
    from support.road import jobset
    run = real_co2_vibration
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    d = _the_result(run)
    folder = run.attempt("freq")
    result = on_label_at(folder, ROLE_SPECTRA)
    optical = on_label_at(folder, ROLE_OPTICAL)
    label = task_of(run.bundle).label

    # THE LOAD DOOR, asked as the page asks it.
    got = spectra_served(web_client, monkeypatch, result,
                         raman={"laser_nm": _LASER_NM})
    assert "raman_said" not in got, got
    view = got["raman"]
    assert view["laser_nm"] == _LASER_NM, view
    assert view["broaden_ev"] == view["run_broaden_ev"], view
    assert view["direction_name"] == "z", view
    rows = {m["index_1based"]: m for m in view["modes"]}
    # EVERY MODE CITED, THE BENDS LEFT OUT (`engines/vibration-raman.md` § 3).
    assert {m: rows[m]["state"] for m in rows} == {
        m: ("finished" if m in _ON_MODES else "left out")
        for m in _EVERY_MODE}, rows
    apart, together = _stretches(d)
    for key in ("strength_laser_a4_amu", "strength_static_a4_amu"):
        assert rows[apart][key] > CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU, rows
        assert rows[together][key] < 1e-2 * rows[apart][key], rows
    assert rows[apart]["relative"] == pytest.approx(1.0), rows
    assert script_view(result, laser_nm=_LASER_NM).to_wire() == view
    # ...AND FROM EITHER OTHER FORM A VIBRATION IS READ FROM
    # (`engines/vibration-postprocessing.md` § 1): the run's folder, its
    # result's; the data file, the view of the same numbers, derived from
    # the data file by its own name and sha256.
    assert script_view(folder, laser_nm=_LASER_NM).to_wire() == view
    data_file = result.with_name(f"{label}.spectra.nc")
    from_nc = script_view(data_file, laser_nm=_LASER_NM).to_wire()
    assert from_nc["derived_from"][0] == {"name": data_file.name,
                                          "sha256": sha256_of(data_file)}
    assert {k: v for k, v in from_nc.items() if k != "derived_from"} == {
        k: v for k, v in view.items() if k != "derived_from"}
    # THE VERDICT AS THE RULE READS THIS RUN (`engines/vibration-raman.md` § 2; the method's
    # § 3.2b): at its 150 Ry mesh the two stretches mix, the antisymmetric one
    # keeping 0.5 % of the other -- above a
    # ten-thousandth of the strongest, the cut: both read Raman-active; the
    # widest gap beside it, some 2.3 decades, its middle above a thousandth
    # of the strongest, named too high to be the line between bands and
    # leftovers.  Each mode's frames pushed its most-moving atom the
    # force-constant step.
    strong, weak = (rows[apart]["strength_laser_a4_amu"],
                    rows[together]["strength_laser_a4_amu"])
    cut = view["cut"]
    assert (view["band"], {m: rows[m]["raman_active"] for m in _ON_MODES}) == (
        {"holds_a_band": True, "found": "gap too high"},
        {apart: True, together: True}), view
    assert cut["cut_a4_amu"] == pytest.approx(1e-4 * strong), cut
    assert "a ten-thousandth of the strongest" in cut["words"], cut
    assert cut["widest_gap_decades"] == pytest.approx(math.log10(strong / weak))
    assert (f"the widest gap among the strengths, "
            f"{math.log10(strong / weak):.1f} decades" in cut["words"]
            and "above a thousandth of the strongest" in cut["words"]), cut
    delta = d["engine_metadata"]["fc_displacement_ang"]
    assert [rows[m]["largest_move_ang"] for m in _ON_MODES] == \
        pytest.approx([delta, delta], rel=1e-9), rows
    assert view["step_words"] == (
        f"the force-constant displacement, {delta:.4g} Å for each mode's "
        f"most-moving atom"), view["step_words"]
    # THE SHARE IS THE PERSON'S (§ 6.6; the user, 2026-11-30): asked at a
    # hundredth of the strongest, the antisymmetric stretch --
    # 5.1e-3 of the other at this mesh -- reads inactive, the cut a
    # hundredth of the strongest, its words naming the share, the share said
    # back.
    strict = spectra_served(web_client, monkeypatch, result,
                            raman={"laser_nm": _LASER_NM},
                            activity_share=1e-2)
    at = {m["index_1based"]: m for m in strict["raman"]["modes"]}
    assert {m: at[m]["raman_active"] for m in _ON_MODES} == {
        apart: True, together: False}, strict["raman"]["cut"]
    assert (strict["raman"]["cut"].get("share"),
            strict.get("activity_share")) == (1e-2, 1e-2)
    assert strict["raman"]["cut"]["cut_a4_amu"] == pytest.approx(1e-2 * strong)
    # ...its words the line in exactly three significant figures.
    line = f"{1e-2 * strong:#.3g}".rstrip(".")
    assert strict["raman"]["cut"]["words"].startswith(
        f"Raman-active above {line} Å⁴/amu, a hundredth of the strongest;"), \
        strict["raman"]["cut"]["words"]
    # ...THE SCRIPT'S DOOR at it the load door's view.
    assert script_view(result, laser_nm=_LASER_NM,
                       activity_share=1e-2).to_wire() == strict["raman"]
    # ...AND THE FREE ATOMS' INFRARED AT IT (§ 5.10 ②; the user, 2026-11-30:
    # each channel's own mark): each mode's mark its strength along z
    # against the share of the strongest, the cut naming the share -- the
    # symmetric stretch, 0.5 % of the other at this mesh,
    # inactive at a hundredth and active at the default.
    marks = {}
    for share, served in ((1e-2, strict), (1e-4, got)):
        view_ir = served["infrared"]
        top = max(m["intensity_km_mol"] for m in view_ir["modes"])
        marks[share] = {m["index_1based"]: m.get("ir_active")
                        for m in view_ir["modes"]}
        assert marks[share] == {
            m["index_1based"]: m["intensity_km_mol"] > share * top
            for m in view_ir["modes"]}, view_ir["modes"]
        assert view_ir.get("cut", {}).get("share") == share, view_ir
    assert (marks[1e-2][apart], marks[1e-4][apart]) == (False, True), marks

    # THE EXPORT AT THAT LASER, both forms, outside the calculation.
    before = all_written(run.bundle)
    for fmt in ("netcdf", "csv"):
        said = jobset("export", "--bundle", run.bundle, "--format", fmt,
                      "--to", tmp_path, "--laser-nm", _LASER_NM)
        assert said.exit_code == 0, said.output
        # ...NO NOTE FOR A CALL LEFT OUT (`model/datafiles.md` § 9.5): a
        # mode off is the person's choice, never a run that gives nothing.
        assert "gives no step" not in said.output, said.output
    assert all_written(run.bundle) == before, "nothing written in it"
    spectra_nc = result.with_name(f"{label}.spectra.nc")
    out = tmp_path / f"{label}.vibration-netcdf"
    assert sorted(f.name for f in out.iterdir()) == sorted(
        [spectra_nc.name, optical.name, f"{label}.raman.nc",
         f"{label}.steps.nc"])
    # ITS RUNS' STEPS (`model/datafiles.md` § 9.5): its relaxation's, its
    # force constants' and each optical call's run, by its calls' own file;
    # a step with an energy ran an SCF, its last row's energy the step's
    # (§ 2a rule 2, § 9.0.6); each row as the run door hands it back.
    from molbuilder.postprocess import read_steps, read_steps_data
    from molbuilder.spectra.optical_data import read_optical_data as calls_of
    steps_file = read_steps_data(out / f"{label}.steps.nc")
    by = {g: {k: v["data"] for k, v in
              steps_file["groups"][g]["variables"].items()}
          for g in ("runs", "steps", "steps/scf")}
    ran = [str(r) for r in by["runs"]["run"]]
    freq = folder.relative_to(run.bundle).as_posix()
    assert sorted(ran) == sorted(
        [f"{freq}/relax", f"{freq}/fc"]
        + [f"{freq}/{f['call']}" for f in calls_of(optical)["frames"]]), ran
    energy, scf = by["steps"]["total_energy_ev"], by["steps/scf"]
    from molbuilder.siesta.vibration_phases import FC, RELAX
    said = dict(zip(ran, (str(w) for w in by["runs"]["said"])))
    at = 0
    for name in ran:            # every run that ran gives its steps
        if name.rsplit("/", 1)[-1] not in (RELAX, FC, *_RUN_CALLS):
            # A CALL LEFT OUT gave none, and the file says so in the run
            # door's words (§ 9.5; `runs-of-points.md` § 1.2, rule 9).
            assert said[name] == "left out -- its mode is off", (name, said)
            continue
        mine = read_steps(run.bundle / name)
        for s, cycles in enumerate(mine.scf_rows):
            i = at + s
            if np.isfinite(energy[i]):
                assert scf["scf_cycles"][i] == len(cycles) > 0, (name, s)
                np.testing.assert_allclose(
                    scf["scf_energy_ev"][i, len(cycles) - 1], energy[i],
                    atol=1e-4)
            else:       # the final geometry a relaxation ends on ran none
                assert scf["scf_cycles"][i] == -1 and not cycles, (name, s)
            np.testing.assert_allclose(scf["scf_energy_ev"][i, :len(cycles)],
                                       [c["energy"] for c in cycles])
        at += len(mine.energy_ev)
    assert at == len(by["steps"]["step"]) > 0
    # ...WHAT THE STEPS WERE DERIVED FROM, the engine in its table's words
    # (`model/datafiles.md` § 9.5; the user, 2026-11-22).
    assert xarray.load_dataset(out / f"{label}.steps.nc").attrs[
        "source"].startswith("derived from SIESTA's output of each run")
    for kept in (spectra_nc, optical):
        assert (out / kept.name).read_bytes() == kept.read_bytes(), kept
    # THE OPTICAL CALLS' FILE, exported, reads through the script's door
    # with its atom index map (§ 10's table): the run's own frames.
    from molbuilder.postprocess import read_optical_data
    from molbuilder.spectra.optical_data import read_optical_data as own
    got = read_optical_data(out / optical.name)
    assert [f["call"] for f in got["frames"]] == [
        f["call"] for f in own(optical)["frames"]]
    assert got["atom_index_map"] is not None
    data = read_raman_data(out / f"{label}.raman.nc")
    # THE CUT AND THE STEP, read back as the view states them
    # (`model/datafiles.md` § 9.4): `/verdict`'s numbers and its words, the
    # step's rule and its words.
    assert data["cut"] == {k: pytest.approx(v, rel=1e-12)
                           if isinstance(v, float) else v
                           for k, v in view["cut"].items()}, data["cut"]
    assert data["band"] == view["band"], data["band"]
    assert (data["step"], data["step_words"]) == (
        view["step"], view["step_words"]), data
    assert data["derived_from"] == [
        {"name": result.name, "sha256": sha256_of(result)},
        {"name": optical.name, "sha256": sha256_of(optical)}]
    # THE ENGINE, said once (`model/datafiles.md` § 3a): the view states
    # the SIESTA its optical calls' file states, in `engine_version` and in
    # its source beside what it was derived from.  THE SILENT FAILURE: a
    # view naming no version, or another, than the calls it was made from.
    computed = own(optical)["engine_version"]
    assert data["engine_version"] == computed != "", data["engine_version"]
    stated = xarray.load_dataset(out / f"{label}.raman.nc").attrs["source"]
    assert f"computed by SIESTA {computed}" in stated \
        and stated.startswith("derived from "), stated
    assert (data["laser_nm"], data["broaden_ev"]) == (
        view["laser_nm"], view["broaden_ev"])
    # EACH MODE'S ROW WHOLE, and the light's direction and the spin
    # channels summed, as the door's view states them: every value the file
    # copies at its record key and every record it holds as text
    # (`model/datafiles.md` § 3, § 9.4).  THE SILENT FAILURE: a field the
    # writer leaves out of the copy -- its fill read back -- or a record
    # written otherwise than the view states it.
    for row in data["modes"]:
        # ...each strength's words are the page's, served beside the number
        # and never filed (`web/web-api.md`).
        door = {k: v for k, v in rows[row["index_1based"]].items()
                if not k.endswith("_words")}
        assert row == {k: pytest.approx(v, rel=1e-12)
                       if isinstance(v, float) else v
                       for k, v in door.items()}, (row, door)
    assert (data["direction"], data["spins"]) == (
        view["direction"], view["spins"]), data
    with xarray.open_dataset(out / f"{label}.raman.nc", group="modes") as ds:
        # ...THE MODES ON, numbers; the bends, left out, the fill.
        on = [k for k, m in enumerate(ds["mode"].values)
              if int(m) in _ON_MODES]
        assert [rows[int(ds["mode"].values[k])]["strength_laser_a4_amu"]
                for k in on] == pytest.approx(
            ds["strength_laser_ang4_per_amu"].values[on].tolist(), rel=1e-12)
        assert all(np.isnan(ds["strength_laser_ang4_per_amu"].values[k])
                   for k in range(len(ds["mode"])) if k not in on)
    tables = tmp_path / f"{label}.vibration-csv" / f"{label}.raman"
    assert (tables / "README.txt").is_file()
    with (tables / "modes" / "mode.csv").open() as fh:
        table = list(csv.DictReader(fh))
    column = next(k for k in table[0]
                  if k.startswith("strength_laser_ang4_per_amu"))
    # THE VIEW'S NUMBERS BY THEIR NAMES IN THE FILE (`model/datafiles.md`
    # § 9.4), the view's own fields beside them: the reader hands back the
    # fields, the file holds the names.  THE SILENT FAILURE: a writer still
    # naming them by the fields -- a script by the catalogue finds nothing.
    root = xarray.load_dataset(out / f"{label}.raman.nc")
    assert float(root.cell_volume_ang3) == view["cell_volume_a3"]
    assert float(root.band_floor_ang4_per_amu) == \
        CHANNEL_PRESENT_FLOOR_RAMAN_A4_AMU
    alpha = xarray.load_dataset(out / f"{label}.raman.nc", group="equilibrium")
    for name, field in (("alpha_static_ang3", "alpha_static_a3"),
                        ("alpha_laser_real_ang3", "alpha_laser_real_a3"),
                        ("alpha_laser_imag_ang3", "alpha_laser_imag_a3")):
        assert float(alpha[name]) == pytest.approx(view[field], rel=1e-12)
    # THE VIBRATION RESULT'S OWN DATA FILE, by the catalogue's names
    # (§ 9.2), the result's keys' values beside them.
    def same(got, want):
        np.testing.assert_array_equal(
            np.asarray(got, dtype=float),
            np.asarray(np.nan if want is None else want, dtype=float))
    held = xarray.load_dataset(out / spectra_nc.name, group="modes")
    for k, m in enumerate(d["modes"]):
        same(held.ir_intensity_km_per_mol.values[k], m["ir_intensity_km_mol"])
        same(held.raman_activity_ang4_per_amu.values[k],
             m["raman_activity_a4_amu"])
    charges = xarray.load_dataset(out / spectra_nc.name,
                                  group="partial_charges")
    assert float(charges.fc_displacement_ang) == \
        d["partial_charges"]["displacement_ang"]
    top = xarray.load_dataset(out / spectra_nc.name)
    for key, value in (d.get("relaxation") or {}).items():
        if key in ("max_force_eh_bohr", "max_force_all_atoms_eh_bohr"):
            same(top[f"relaxation_{key.replace('eh_bohr', 'eh_per_bohr')}"],
                 value)
    assert {int(r["mode"]): float(r[column]) for r in table
            if int(r["mode"]) in _ON_MODES} == \
        pytest.approx({m: rows[m]["strength_laser_a4_amu"]
                       for m in _ON_MODES}, rel=1e-12)
    # ...AND AT THE SHARE NAMED (`--activity-share`): the view's file and the
    # CSV's tables state the share, the verdicts the door's at it.
    for fmt in ("netcdf", "csv"):
        said = jobset("export", "--bundle", run.bundle, "--format", fmt,
                      "--to", tmp_path / "strict", "--laser-nm", _LASER_NM,
                      "--activity-share", 1e-2)
        assert said.exit_code == 0, said.output
    data = read_raman_data(tmp_path / "strict" / f"{label}.vibration-netcdf"
                           / f"{label}.raman.nc")
    assert (data["cut"], {r["index_1based"]: r["raman_active"]
                          for r in data["modes"]
                          if r["index_1based"] in _ON_MODES}) == (
        {k: pytest.approx(v, rel=1e-12) if isinstance(v, float) else v
         for k, v in strict["raman"]["cut"].items()},
        {apart: True, together: False}), data["cut"]
    tables = (tmp_path / "strict" / f"{label}.vibration-csv"
              / f"{label}.raman")
    with (tables / "verdict" / "scalars.csv").open() as fh:
        (verdict,) = list(csv.DictReader(fh))
    assert float(verdict[next(k for k in verdict
                              if k.startswith("share"))]) == 1e-2, verdict
    assert any(line.lstrip().startswith("share") and "the share" in line
               for line in (tables / "README.txt").read_text().splitlines())
    # ...A SHARE NAMED WITH NO LASER, refused in the export's words: the
    # Raman view's, taken at a laser (`engines/vibration-raman.md` § 2) -- each ask named as the
    # command line writes it (`model/datafiles.md` § 5a).
    alone = jobset("export", "--bundle", run.bundle, "--format", "netcdf",
                   "--to", tmp_path / "alone", "--activity-share", 1e-2)
    assert alone.exit_code != 0 and (
        "--activity-share is the Raman view's, taken at a laser -- name the "
        "laser (--laser-nm) too") in alone.output, alone.output


def test_the_methods_paragraph_says_the_step_and_the_cut(
        real_co2_vibration, web_client, monkeypatch):
    """THE METHODS PARAGRAPH (`engines/vibration-siesta-run.md` § 8, `engines/vibration-raman.md` § 2;
    `web/spectra.md` § 3.3): the run's own says what each mode computed
    was pushed by, in the step's words; with a view shown at 633 nm the load
    door's adds the view's sentence, its step the view's words and its
    last clause each mode's verdict taken against the strongest real mode,
    in the cut's words as served.  THE SILENT FAILURE: a paragraph saying
    one step or cut while the strengths were taken with another."""
    from conftest import point_the_one_door_at
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.pages import spectra_served
    run = real_co2_vibration
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    d = _the_result(run)
    assert ("at ±δQ along each mode computed, pushed by the force-constant "
            "displacement. Modes 1 and 2 were left out: their weight was "
            "0.") in d["methods_text"], d["methods_text"]
    got = spectra_served(web_client, monkeypatch,
                         on_label_at(run.attempt("freq"), ROLE_SPECTRA),
                         raman={"laser_nm": _LASER_NM})
    view = got["raman"]
    said = got["methods_text"]
    assert f"at ±δQ along each mode (pushed by {view['step_words']})" in \
        said, said
    # ...ITS LAST CLAUSE, the paragraph's last before the bibliography.
    assert said.partition("\n**Bibliography**")[0].rstrip().endswith(
        "Each mode's verdict is taken against the strongest real mode's "
        f"strength: {view['cut']['words']}."), said


def test_ticked_the_run_measures_at_the_geometry_as_given(ticked):
    """The box ticked: no relaxation -- the run's one call is the force
    constants at the geometry as given, the reference forces judged by the
    template's tolerance -- the road's CO2, one C=O long, is no stationary
    point, and the result says so.

    The thermochemistry is summed at the TEMPLATE'S temperature, which is
    one meaning on both engines (§ 3.1): set to 350 K here, it reaches the
    result through the deck's `vibration` block -- and a vibrational-only
    result records no pressure, since none enters it (§ 4.7).

    MUTATION THIS MUST FAIL AGAINST: prep leaving the temperature out of the
    block -- the record step then refuses the deck and the launch fails.
    """
    from molbuilder.constants import HARTREE_BOHR_EV_ANGSTROM_ASE
    from molbuilder.siesta.vibration_phases import FC
    status, _folder = _the_run(ticked)
    assert status.detail == "fc done", status.detail
    assert _index_of(ticked)["facts"]["phases"] == [FC]
    assert notified(ticked, "freq") == ["start", "finish"]
    d = _the_result(ticked)
    # THE FORCE CONSTANTS END THE RUN, so the finish says their outcome
    # (`run-reports.md` § 2.9), with the result's own stationarity verdict.
    finish, = told(ticked, "finish", "freq")
    assert finish.startswith(
        f"finished (the force constants: {len(d['modes'])} modes, "), finish
    stationary = {True: "a stationary point",
                  False: "not a stationary point"}[
                      d["relaxation"]["converged"]]
    assert f"-- {stationary} at this level of theory)" in finish, finish
    assert "| the run: fc done |" in finish, finish
    _common_assertions(d, optical=False)
    assert d["thermo"]["temperature_K"] == 350.0, d["thermo"]["temperature_K"]
    assert d["thermo"]["pressure_atm"] is None
    assert 350.0 in d["thermo"]["grid"]["temperatures_K"]
    assert d["relaxation"]["already_relaxed"] is True
    # nothing relaxed: the force-constant call itself never does
    assert d["phase_relaxation"] == "not requested"
    assert d["relaxation"]["enabled"] is False
    # at the geometry as given, in the user order, placed in its box as the deck
    # states it -- design + applied_offset (`model/structure-periodicity.md`
    # § 6.0) -- and judged off a stationary point by the template's 0.01 eV/A
    from molbuilder.deck_record import extract_engine_offset
    from molbuilder.runs import run_of
    deck = run_of(ticked.call("freq", FC)).deck.read_text()
    placed = (np.asarray(CO2["positions"], dtype=float)
              + extract_engine_offset(deck)["applied_offset"])
    assert np.allclose(d["structure"]["positions"], placed, atol=1e-6)
    assert d["relaxation"]["converged"] is False
    assert d["relaxation"]["max_force_eh_bohr"] \
        > 0.01 / HARTREE_BOHR_EV_ANGSTROM_ASE


def test_the_result_keeps_the_structures_notes(ticked):
    """`engines/vibration.md` § 6.10, part 1: the result's structure keeps
    `info` "as the run was given it, on both engines" -- "the input's own run
    records stay behind" (the user, 2026-11-18: "Keep them, as PySCF
    does").

    THE SILENT FAILURE: every SIESTA vibration's structure with no notes,
    the person's dropped where PySCF's are kept."""
    d = _the_result(ticked)
    assert d["structure"]["info"] == {"source": NOTES["source"]}, \
        d["structure"]["info"]


def test_a_raman_view_of_a_run_with_compute_raman_off_names_the_setting(
        ticked):
    """`engines/vibration-raman.md` § 2: a Raman view asked of a
    result whose run computed no Raman -- the box ticked, *Compute Raman*
    left off, its default -- is refused naming the route, and says the
    setting that turns it on.  Asked as a person's script asks it
    (`postprocess.raman_view`), of the run's own result.  THE SILENT
    FAILURE (to 2.94.1): a dead end -- *there is no spectrum to take a
    laser to* and nothing after it."""
    from molbuilder.postprocess import raman_view
    from molbuilder.spectra.raman import RamanError
    with pytest.raises(RamanError) as refused:
        raman_view(_the_run(ticked)[1], laser_nm=633.0)
    said = " ".join(str(refused.value).split())
    assert ("there is no spectrum to take a laser to; Compute Raman intensities was off, "
            "so the run computed no Raman -- turn it on and run the "
            "vibration again") in said, said


#: named: a hidden Plotly node resized on load logs this, and nothing else
#: may.
_PLOTLY_HIDDEN_RESIZE = "Resize must be passed a displayed plot div"


def _shown(page, selector):
    """Whether ``selector`` takes up space on the page -- its computed
    display, up its ancestors, never its attribute."""
    return page.evaluate(
        "(sel) => { const e = document.querySelector(sel);"
        "  return !!e && e.getClientRects().length > 0; }", selector)


def test_the_results_tab_shows_a_siesta_vibrations_free_atoms_infrared(
        ticked, page, monkeypatch):
    """**The ticked road's result, looked at** (`web/spectra.md` § 2.1,
    § 3.2), opened the way a person opens it, through the tab's dropdown:

    * the free atoms' infrared shown when it opens -- the oxygens, the
      carbon held -- along z by Hirshfeld charges: a spectrum, the column
      titled with its note's mark, a number in every cell, its note under the table
      naming the free atoms, the light and the charges, the run summary
      saying the same and its *Engine* line the engine table's words; no
      choice of atoms anywhere;
    * the bar above the chart holding *Light along*, *Charges* and the
      share its marks are taken at, *Active above*, no Raman boxes -- the
      run asked for none -- and *Update* disabled;
    * a change in the bar asks nothing: the line says it waits, the column
      and its note stay as they were; *Update* asks the load door under the
      page busy fence, and the view, its note and the summary follow;
    * the modes table without the columns the route cannot compute, and the
      run summary saying the Raman was *not requested* and the probe *not
      computed on this route* (§ 9b.3); no phase dot for Raman or the probe
      (§ 3);
    * the electronic-structure tab naming the planned projected density of
      states, never PySCF's ``es_mode_selection`` (§ 9b.3);
    * the thermochemistry labelled as vibrational contributions, no
      pressure, its bars the file's own numbers -- summing to ``F_vib`` (§ 3;
      `engines/vibration.md` § 4.7).

    Every hiding is read from the COMPUTED style, never the attribute or the
    class: a ``display`` rule of the element's own beats ``[hidden]``.  The
    silent failure: an infrared of another set of atoms than the free ones,
    a bar change applied without Update, or Update asking outside the fence.
    """
    from conftest import point_the_one_door_at
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.live_server import serve
    from support.sidebar import result_picked, results_on
    point_the_one_door_at(ticked.tree.parent, monkeypatch.setenv)
    d = _the_result(ticked)
    attempt = ticked.attempt("freq")
    result = on_label_at(attempt, ROLE_SPECTRA)

    def summary():
        return page.evaluate("""() => {
            const dl = document.getElementById("results-summary-list");
            const out = {};
            dl.querySelectorAll("dt").forEach(dt => {
                out[dt.textContent] = dt.nextElementSibling.textContent; });
            return out; }""")

    def cells():
        return page.eval_on_selector_all(
            "#modes-tbody td.ir-col", "ts => ts.map(t => t.textContent)")

    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: (errors.append(m.text)
                                  if m.type == "error" else None))
    with serve() as base:
        results_on(page, base, attempt)
        result_picked(page, str(result))
        page.wait_for_selector("#modes-tbody tr", state="attached",
                               timeout=30000)

        # THE FREE ATOMS' INFRARED ON OPEN (§ 3.2): a spectrum, the column
        # titled short with its note, a number in every cell, the summary
        # naming the view -- and no choice of atoms (below, the bar).
        page.wait_for_function(
            "() => document.getElementById('ir-col-head').textContent"
            "  === 'IR* (km/mol)'", timeout=20000)
        assert page.inner_text("#spectrum-heading") == "Spectrum"
        assert _shown(page, "#broadening-fwhm")
        assert not _shown(page, "#spectrum-absent")
        assert page.locator("#modes-tbody tr").count() == len(d["modes"])
        along_z = cells()
        assert len(along_z) == len(d["modes"]) and "—" not in along_z, \
            along_z
        note = page.inner_text("#note-ir")
        assert note == (
            "* IR — how strongly this vibration absorbs infrared light "
            "polarized along z. It is the square of how much the free atoms' "
            "(2) dipole along z changes as the vibration moves them, the "
            "dipole built from each free atom's Hirshfeld charge. Held atoms "
            "are not counted. Zero means light along z does not see this "
            "vibration."), note
        assert page.inner_text("#charge-col-head") == \
            "Charge moved† (e/(amu½·Å))"
        assert page.inner_text("#note-charge").startswith(
            "† Charge moved — how much electric charge the free atoms gain "
            "or lose as this vibration moves them, per unit of vibration "
            "(Hirshfeld charges). Positive: they lose electrons. Negative: "
            "they gain electrons."), \
            page.inner_text("#note-charge")
        assert _shown(page, "#ir-explain")
        assert summary()["IR intensities"] == (
            "from the run's charges — the free atoms (2), along z, "
            "Hirshfeld"), summary()["IR intensities"]
        # THE ENGINE AS THE ENGINE TABLE NAMES IT, its version the result's
        # (`web/spectra.md` § 6) -- never the file's key, `siesta`.
        from molbuilder.engine_table import engine
        assert summary()["Engine"] == (
            f"{engine(d['engine']).words} {d['engine_version']}"), \
            summary()["Engine"]

        # THE BAR (§ 2.1): the light and the charges, no Raman -- the run
        # asked for none -- and nothing to update.  NO SET OF ATOMS IS
        # CHOSEN on the page (§ 3.2: "No set of atoms is chosen anywhere");
        # the bar's shown controls are *Light along*, *Charges* and the
        # share the infrared view's marks are taken at, *Active above*, by
        # the label a person reads, and nothing else (§ 2.1: a control shows
        # only where the result has its choice; the share's wherever a mark
        # is drawn).
        assert _shown(page, "#view-bar")
        assert _shown(page, "#ir-direction") and _shown(page, "#ir-partition")
        shown_controls = page.evaluate("""() => [...document.querySelectorAll(
            '#view-bar select, #view-bar input')]
            .filter(e => e.getClientRects().length > 0)
            .map(e => { const l = e.closest('label');
                        const s = l && l.querySelector('span');
                        return s ? s.textContent : e.id; })""")
        assert shown_controls == ["Light along", "Charges", "Active above"], \
            shown_controls
        assert not _shown(page, "#raman-controls")
        assert not _shown(page, "#ir-absent")
        assert page.is_disabled("#view-update")

        # A CHANGE ASKS NOTHING UNTIL UPDATE: the line says it waits, the
        # view on screen stays the one its note names.
        page.select_option("#ir-direction", value="x")
        assert page.inner_text("#view-status") == \
            "changed — Update to show it"
        assert not page.is_disabled("#view-update")
        assert page.inner_text("#note-ir").startswith(
            "* IR — how strongly this vibration absorbs infrared light "
            "polarized along z."), \
            page.inner_text("#note-ir")
        assert cells() == along_z

        # UPDATE, UNDER THE FENCE (`ui-contract.md` § 10): each claim's
        # reason the bar's.
        page.evaluate("""() => {
            const fence = window.molbuilder.pageBusy, claim = fence.claim;
            window.__claims = [];
            fence.claim = function (reason, cancelers) {
                window.__claims.push(reason);
                return claim.call(fence, reason, cancelers); }; }""")
        # HELD, THEN CANCELLED (§ 2.1): while Update's ask is out the window
        # is covered; Cancel aborts it and nothing is committed -- the ask
        # withdrawn, no answer reaching the page, the view still along z
        # and the bar still reading *changed*.  OUT UNTIL CANCEL IS PRESSED
        # (`process/testing.md` § 5, *An order is held*): Update's real
        # request held at the browser and let go once Cancel is pressed, so
        # an answer, if one came, would be the server's -- never one made up
        # here.
        held = []
        page.route("**/api/spectra/load", lambda route: held.append(route))
        page.click("#view-update")
        page.wait_for_function(
            "() => window.molbuilder.pageBusy.isClaimed()", timeout=20000)
        assert _shown(page, ".page-busy-cover")
        page.click(".page-busy-cancel")
        page.wait_for_function(
            "() => !window.molbuilder.pageBusy.isClaimed()", timeout=20000)
        assert len(held) == 1, f"Update asked the load door {len(held)} times"
        update = held.pop()
        update.continue_()
        page.unroute("**/api/spectra/load")
        assert update.request.response() is None, (
            "Cancel left Update's ask out: the server's answer reached the "
            "page")
        assert page.inner_text("#note-ir").startswith(
            "* IR — how strongly this vibration absorbs infrared light "
            "polarized along z."), \
            page.inner_text("#note-ir")
        assert cells() == along_z
        # the bar drawn again by a touch of another choice, there and back:
        # still x against the z applied
        page.select_option("#ir-partition", value="voronoi")
        page.select_option("#ir-partition", value="hirshfeld")
        assert page.inner_text("#view-status") == \
            "changed — Update to show it"
        assert not page.is_disabled("#view-update")
        # ...AND LET THROUGH: the view, its note and the summary along x.
        page.click("#view-update")
        page.wait_for_function(
            "() => document.getElementById('note-ir').textContent"
            "  .startsWith('* IR — how strongly this vibration absorbs '"
            "  + 'infrared light polarized along x.')",
            timeout=20000)
        assert page.evaluate("() => window.__claims") == [
            "Updating the spectrum…"] * 2
        assert not page.evaluate("() => window.molbuilder.pageBusy"
                                 ".isClaimed()")
        assert summary()["IR intensities"] == (
            "from the run's charges — the free atoms (2), along x, "
            "Hirshfeld"), summary()["IR intensities"]
        along_x = cells()
        assert "—" not in along_x and along_x != along_z, along_x
        assert page.is_disabled("#view-update")
        assert page.inner_text("#view-status") == ""

        # THE TABLE AND THE SUMMARY BY ROUTE (§ 9b.3): what SIESTA cannot
        # compute has no column, and the summary says so for each.
        for col in ("raman_activity_a4_amu", "has_es", "gap_eq_ev"):
            assert not _shown(page, f'#modes-table th[data-col="{col}"]'), col
        assert _shown(page, '#modes-table th[data-col="frequency_cm1"]')
        assert _shown(page, '#modes-table th[data-col="ir_intensity_km_mol"]')
        assert _shown(page, '#modes-table th[data-col="charge_moved"]')
        said = summary()
        assert said["Raman"] == "not requested", said["Raman"]
        assert said["Per-mode orbital energies"].startswith(
            "not computed on this route"), said["Per-mode orbital energies"]

        # A DOT FOR EACH PHASE THE RUN HAS, BY ROUTE (§ 3;
        # `engines/vibration-siesta-run.md` § 8): no Raman -- no optical calls
        # were asked -- and no probe; the infrared complete, its charges
        # stored (`ir_route` `charges`).
        assert _shown(page, '.spectra-phase-dot[data-phase="frequencies"]')
        assert not _shown(page, '.spectra-phase-dot[data-phase="raman"]')
        assert not _shown(page, '.spectra-phase-dot[data-phase="es"]')
        assert _shown(page, '.spectra-phase-dot[data-phase="ir"]')
        assert "spectra-phase-complete" in page.get_attribute(
            '.spectra-phase-dot[data-phase="ir"]', "class")

        # THE ELECTRONS' RESPONSE: planned, and named as what it will be.
        page.click("#mode-tabbtn-es")
        es = page.inner_text("#es-bar-diagram")
        assert "projected density of states" in es, es
        assert "es_mode_selection" not in es and "Mode selection" not in es, es

        # THE THERMOCHEMISTRY BY ITS REGIME (§ 3): vibrational
        # contributions, and no pressure -- none entered them.
        assert d["thermo"]["regime"] == "vibrational-only"
        page.click("#mode-tabbtn-thermo")
        note = page.inner_text("#thermo-note")
        assert "vibrational contributions only" in note, note
        assert "F_vib" in note and "S_vib" in note, note
        assert "P =" not in note and "atm" not in note, note
        # ...and its bars are the file's: SIESTA carries no electronic
        # energy, so the reference is zero, the parts add up to the last
        # bar and the last bar is the file's own F_vib (§ 3).
        from molbuilder import constants as C
        kcal = C.HARTREE_EV / C.KCAL_MOL_EV
        bars = page.wait_for_function(
            "() => { const d = document.getElementById('thermo-decomp');"
            "  return d && d.data && d.data[0]"
            "  ? {x: d.data[0].x, y: d.data[0].y} : null; }",
            timeout=20000).json_value()
        assert bars["x"] == ["ZPE", "U_vib", "−T·S_vib", "F_vib"], bars["x"]
        y = bars["y"]
        assert d["equilibrium"]["scf_energy_eh"] is None
        assert sum(y[:-1]) == pytest.approx(y[-1], abs=1e-9), y
        assert y[-1] == pytest.approx(d["thermo"]["g_eh"] * kcal, abs=1e-6)
        assert y[0] == pytest.approx(d["thermo"]["zpe_eh"] * kcal, abs=1e-6)

    unexpected = [e for e in errors if _PLOTLY_HIDDEN_RESIZE not in e]
    assert unexpected == [], f"the page reported JS errors: {unexpected}"


def test_the_ladder_names_each_call_of_the_run_in_its_words(
        real_co2_vibration, page, monkeypatch):
    """**The calculation's ladder, looked at** (`web/results.md` § 2.4, § 2.5
    *one wording*; `engines/vibration-siesta-run.md` § 7): opened at the
    calculation's root, the Results tab lists every call of the shared run
    under its stage, each row named by its run and by the call in its one
    wording -- *the relaxation*, *the force constants*, *the equilibrium*,
    each mode's two sides at its frequency
    (`lib/results/point-words.js`).

    And a call picked off the ladder -- the relaxation's row's *open* --
    shows the file its own folder opens, the Result file menu's first row
    naming it (§ 2.4: *(showing <file>, a run picked from the ladder)*).
    A call left out -- each bend's -- reads *left out* and its reason.

    THE SILENT FAILURES: every call's row reading ``run-0`` alone -- eight
    rows of one name, a person unable to tell the relaxation from an
    optical call without opening each; and a call's *open* showing another
    folder's file -- the run's -- while the page says that call is shown.

    MUTATIONS THIS MUST FAIL AGAINST: the ladder naming a row from its
    voltage alone (a transport point's words only); a pick asking another
    folder than the row's."""
    from conftest import point_the_one_door_at
    from molbuilder.runs import openable
    from molbuilder.siesta.vibration_phases import FC, RELAX, calls_of
    from support.live_server import serve
    from support.sidebar import results_on
    run = real_co2_vibration
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)

    # WHAT EACH ROW IS NAMED BY, the contract's words for each call the
    # run's index lists, read by its one reader (`web/results.md` § 2.5: a
    # mode's frequency in whole wavenumbers).
    def said(c):
        if c.phase == RELAX:
            return "the relaxation"
        if c.phase == FC:
            return "the force constants"
        if c.mode is None:
            return "the equilibrium"
        return (f"mode {c.mode} ({int(round(c.frequency_cm1))} "
                f"cm\u207b\u00b9), "
                + ("+\u03b4Q" if c.side > 0 else "\u2212\u03b4Q"))
    calls = calls_of(_index_of(run))
    assert {c.phase for c in calls} >= {RELAX, FC, "optical"}, calls
    # THE RUN'S OWN ROW too, named by its run alone, before its calls'
    # (`web/results.md` § 2.4: a run of points as the run it is).
    want = sorted(["run-0"] + [f"run-0 \u00b7 {said(c)}" for c in calls])

    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    with serve() as base:
        results_on(page, base, run.bundle)
        page.locator(".results-ladder").wait_for(state="visible",
                                                  timeout=30000)
        page.locator(".results-ladder-table tr.is-run").first.wait_for(
            timeout=30000)
        names = page.eval_on_selector_all(
            ".results-ladder-table tr.is-run",
            "rows => rows.map(r => r.children[1].textContent)")
        cells = page.eval_on_selector_all(
            ".results-ladder-table tr.is-run",
            "rows => rows.map(r => Array.from(r.children,"
            " c => c.textContent))")
        # A CALL PICKED OFF THE LADDER (`web/results.md` § 2.4: "Picking a
        # run shows its result in this panel -- the file that run's own
        # folder would open"): the relaxation's row's *open*, and the panel
        # shows the file the run door opens in the call's own folder
        # (`runs.openable`), the menu's first row naming the file shown.
        opens = Path(openable(run.call("freq", RELAX))[0]).name
        row = page.locator(".results-ladder-table tr.is-run",
                           has_text="the relaxation")
        row.locator(".results-ladder-open[aria-pressed]").click()
        row.locator(".results-ladder-open[aria-pressed='true']").wait_for(
            timeout=20000)
        page.wait_for_function(
            "(t) => { const s = document.querySelector("
            "'#results-file-picker-select');"
            " return s.selectedIndex >= 0"
            "   && s.options[s.selectedIndex].textContent === t; }",
            arg=f"(showing {opens}, a run picked from the ladder)",
            timeout=10000)
    assert sorted(names) == want, (names, want)
    # A CALL LEFT OUT -- the bends', off by the run's *Raman for* -- reads
    # *left out* with the kind's reason on its row (`runs-of-points.md`
    # § 1.3; § 1.2, rule 9), never a call that failed or was never reached.
    by_name = {r[1]: r for r in cells if len(r) > 4}
    for c in calls:
        if c.mode is not None and c.mode not in _ON_MODES:
            r = by_name[f"run-0 \u00b7 {said(c)}"]
            assert "left out" in r[2] and "its mode is off" in r[4], r
    assert errors == [], errors


def test_the_page_asks_the_raman_at_a_laser_and_exports_it(
        real_co2_vibration, page, monkeypatch):
    """**The shared run's Raman, on its page** (`web/spectra.md` § 3.3),
    opened as a person opens it, through the Results tab's dropdown:

    * before a laser is applied, no Raman number -- the Raman column titled
      *Raman strength* with a dash in every cell, the bar's line asking for
      the laser, the run summary saying the same;
    * the laser typed, 633 nm, and *Update* (§ 2.1): the column titled
      with its note's mark, the note naming what was asked (the light's
      direction, the laser, the width -- the run's own), a number for each
      mode computed and *left out* for the others, the static strength beside it,
      the bar's line saying the run's own width, the run summary naming the
      route, the laser and the width;
    * the Raman dot complete -- the route has the phase;
    * each IR cell its number in the words the door serves and its mark
      (§ 3), the free atoms' infrared's;
    * the share's box (§ 2.1) greyed at the door's default, then at a
      hundredth and *Update*: the marks the door's at it -- the antisymmetric
      stretch *inactive* beside its Raman strength, the
      symmetric one beside its infrared one -- the greyed
      text still the default, and the table's CSV each channel's mark under
      a column naming the share;
    * Export as NetCDF hands over one zip holding the run's two data files
      and the view at that laser and share.

    The silent failure: a page showing a number before the laser is named,
    titling SIESTA's strength as PySCF's activity, exporting another view
    than it shows, a share typed and the verdicts kept at the default, or
    the box greyed with a share typed before as if it were the default."""
    import csv
    import io
    import zipfile
    from conftest import point_the_one_door_at
    from molbuilder.runfiles import ROLE_OPTICAL, ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.task import of as task_of
    from support.live_server import serve
    from support.pages import summary_said
    from support.sidebar import result_picked, results_on
    run = real_co2_vibration
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    d = _the_result(run)
    attempt = run.attempt("freq")
    result = on_label_at(attempt, ROLE_SPECTRA)
    optical = on_label_at(attempt, ROLE_OPTICAL)
    label = task_of(run.bundle).label

    def column(selector):
        return page.eval_on_selector_all(
            f"#modes-tbody td{selector}", "ts => ts.map(t => t.textContent)")

    def summary(line):
        return summary_said(page, line)

    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: (errors.append(m.text)
                                  if m.type == "error" else None))
    with serve() as base:
        results_on(page, base, attempt)
        result_picked(page, str(result))
        page.wait_for_selector("#modes-tbody tr", state="attached",
                               timeout=30000)

        # NO NUMBER BEFORE THE LASER IS NAMED; the bar's line asks for it.
        assert _shown(page, "#view-bar")
        assert _shown(page, "#raman-laser") and _shown(page, "#raman-broaden")
        assert page.inner_text("#raman-col-head") == "Raman strength (Å⁴/amu)"
        assert set(column(".raman-col:not(.raman-static-col):not(.raman-stages-col)")) == {"—"}
        assert not _shown(page, "#raman-static-col-head")
        assert not _shown(page, "#note-raman")
        assert page.inner_text("#view-status") == (
            "Raman: type the laser's wavelength — the strength depends on it")
        assert summary("Raman").endswith(
            "type the laser's wavelength — the strength depends on it"), \
            summary("Raman")
        # THE RELAXATION IN ITS RECORD'S OWN WORDS, its run named
        # (`web/spectra.md`, the run summary; `model/parse.md` § 5b.1).
        from molbuilder.siesta.vibration_phases import RELAX
        relaxed_in = run.call("freq", RELAX).relative_to(run.bundle).as_posix()
        assert summary("Relaxation").startswith(
            f"complete — Relaxed on SIESTA in {relaxed_in} "), \
            summary("Relaxation")
        assert _shown(page, '.spectra-phase-dot[data-phase="raman"]')
        assert "spectra-phase-complete" in page.get_attribute(
            '.spectra-phase-dot[data-phase="raman"]', "class")
        # THE SHARE'S BOX (§ 2.1), empty: the door's default greyed in it,
        # as the page's constants serve it.
        assert _shown(page, "#activity-share")
        assert (page.input_value("#activity-share"),
                page.get_attribute("#activity-share", "placeholder")) == (
            "", "0.0001")

        # THE LASER TYPED, then Update (§ 2.1): the door answers, the page
        # draws its answer.
        page.fill("#raman-laser", str(int(_LASER_NM)))
        assert page.inner_text("#view-status").startswith(
            "changed — Update to show it"), page.inner_text("#view-status")
        page.click("#view-update")
        page.wait_for_function(
            "() => document.getElementById('raman-col-head').textContent"
            "  === 'Raman strength‡ (Å⁴/amu)'", timeout=20000)
        # THE RUN'S OWN WIDTH, said on the bar's line, names both notes.
        said = page.inner_text("#view-status")
        head = "Raman: the run's own broadening: "
        assert said.startswith(head) and said.endswith(" eV"), said
        width = said[len(head):-len(" eV")]
        assert page.inner_text("#raman-static-col-head") == \
            "Raman strength, static§ (Å⁴/amu)"
        # THE STEP AND THE CUT IN THE DOOR'S OWN WORDS, as served
        # (`web/spectra.md` § 3.3): the page composes the note around them.
        from molbuilder.postprocess import raman_view as door_view
        served = door_view(result, laser_nm=_LASER_NM).to_wire()
        cut = served["cut"]["words"]
        assert page.inner_text("#note-raman") == (
            "‡ Raman strength — how strongly this vibration scatters laser "
            "light of 633 nm polarized along z. It is the square of how much "
            "the structure's polarizability along z changes as the vibration "
            "moves it, from SIESTA's optical calculation with the atoms "
            f"pushed slightly each way — by {served['step_words']} — the "
            f"absorption spectrum smoothed by {width} eV. "
            f"{cut[0].upper() + cut[1:]} — a mode below the cut reads "
            "inactive beside its number."), page.inner_text("#note-raman")
        assert page.inner_text("#note-raman-static") == (
            "§ Raman strength, static — the same, in the limit of zero light "
            "frequency, so it does not depend on the laser (absorption "
            f"spectrum smoothed by {width} eV). When this limit is "
            "meaningful: the method."), \
            page.inner_text("#note-raman-static")
        laser = column(".raman-col:not(.raman-static-col):not(.raman-stages-col)")
        static = column(".raman-static-col")
        assert _shown(page, "#raman-static-col-head")
        # A NUMBER FOR EACH MODE ON, *left out* for the bends -- the state
        # a cell reads for a side not done (`web/spectra.md` § 3.3).
        expect = ["number" if m["index_1based"] in _ON_MODES else "left out"
                  for m in d["modes"]]
        assert [c if c in ("—", "left out") else "number"
                for c in laser] == expect, laser
        assert [c if c in ("—", "left out") else "number"
                for c in static] == expect, static
        assert summary("Raman").startswith(
            "SIESTA's optical calculation at ±δQ along each mode computed"), \
            summary("Raman")
        assert "; at 633 nm, broadened to " in summary("Raman"), \
            summary("Raman")
        assert summary("Raman").endswith("; " + cut), summary("Raman")
        assert f"pushed by {served['step_words']}" in summary("Raman")
        # EACH CELL'S VERDICT, the door's: a mode it calls inactive reads
        # its number and the word, never hidden (`web/spectra.md` § 3.3).
        inactive = {m["index_1based"] for m in served["modes"]
                    if m["raman_active"] is False}
        assert [c.endswith(" inactive") for c in laser] == [
            m["index_1based"] in inactive for m in d["modes"]], laser
        # ...EACH NUMBER IN THE WORDS THE DOOR SERVES BESIDE IT -- the one
        # wording the cut's sentence writes its numbers in -- the laser's
        # and the static's alike, for each mode computed (a mode left out
        # reads its state, above).
        shown = {m["index_1based"]: m for m in served["modes"]}
        for m, at, still in zip(d["modes"], laser, static):
            if m["index_1based"] in _ON_MODES:
                row = shown[m["index_1based"]]
                assert (at.partition(" ")[0], still) == (
                    row["strength_laser_a4_amu_words"],
                    row["strength_static_a4_amu_words"]), (at, still, row)

        # EACH IR CELL ITS NUMBER IN THE DOOR'S WORDS AND ITS MARK (§ 3): the
        # free atoms' infrared along z, Hirshfeld -- the view the page asks
        # -- marked at the share, as the door serves it.
        from molbuilder.postprocess import infrared_view as door_ir

        def ir_cells(share):
            served = {m["index_1based"]: m for m in door_ir(
                result, direction="z", activity_share=share).to_wire()["modes"]}
            return [served[m["index_1based"]].get("intensity_km_mol_words", "")
                    + (" inactive" if served[m["index_1based"]].get(
                        "ir_active") is False else "") for m in d["modes"]]
        assert column(".ir-col") == ir_cells(1e-4)

        # THE SHARE'S BOX (§ 2.1): a hundredth of the strongest and Update --
        # the door's verdicts at it, the antisymmetric stretch
        # now *inactive* beside its Raman strength, the symmetric stretch
        # beside its infrared one -- its 0.5 % of the other along
        # z, active before; the box's greyed text still the door's default,
        # never the share typed.
        page.fill("#activity-share", "0.01")
        page.click("#view-update")
        page.wait_for_function(
            "() => document.getElementById('view-update').disabled",
            timeout=20000)
        apart, together = _stretches(d)
        assert [c.endswith(" inactive") for c in column(
            ".raman-col:not(.raman-static-col):not(.raman-stages-col)")] == [
            m["index_1based"] == together for m in d["modes"]]
        assert column(".ir-col") == ir_cells(1e-2)
        assert (ir_cells(1e-4)[apart - 1].endswith(" inactive"),
                ir_cells(1e-2)[apart - 1].endswith(" inactive")) == (
            False, True)
        assert page.get_attribute("#activity-share", "placeholder") == \
            "0.0001"
        # ...THE TABLE'S CSV, each channel's mark named with the share it was
        # taken at, the door's marks.
        with page.expect_download() as caught:
            page.click("#modes-csv-btn")
        table = {int(r["index_1based"]): r for r in csv.DictReader(io.StringIO(
            open(caught.value.path(), encoding="utf-8").read()))}
        ir_at = {m.index_1based: m.ir_active for m in door_ir(
            result, direction="z", activity_share=1e-2).modes}
        raman_at = {m["index_1based"]: m["raman_active"]
                    for m in door_view(result, laser_nm=_LASER_NM,
                                       activity_share=1e-2).to_wire()["modes"]}
        mark = lambda v: "" if v is None else str(v).lower()
        assert {k: (r.get("ir_active_along_z_hirshfeld_share_0.01"),
                    r.get(f"raman_active_along_z_633nm_{width}eV_share_0.01"))
                for k, r in table.items()} == {
            k: (mark(ir_at[k]), mark(raman_at.get(k))) for k in table}, table

        # EXPORT, the calculation's, in the Results tab's top line
        # (`web/results.md` § 1.1): the run's data files and the view the
        # page shows, the laser, width and share the viewer hands it.
        with page.expect_download() as caught:
            page.locator(".results-status .export-bar").get_by_role(
                "button", name="NetCDF", exact=True).click()
        download = caught.value
        assert download.suggested_filename == \
            f"{label}.vibration-netcdf.zip", download.suggested_filename
        folder = f"{label}.vibration-netcdf"
        got = Path(download.path()).parent / "unzipped"
        with zipfile.ZipFile(io.BytesIO(Path(download.path()).read_bytes())) \
                as z:
            names = sorted(z.namelist())
            z.extract(f"{folder}/{label}.raman.nc", got)
        assert names == sorted(f"{folder}/{n}" for n in (
            f"{label}.spectra.nc", optical.name, f"{label}.raman.nc",
            f"{label}.steps.nc")), names
        # ...THE VIEW ON SCREEN, read back through its reader: the laser
        # applied, the run's own width.
        from molbuilder.postprocess import read_raman_data
        data = read_raman_data(got / folder / f"{label}.raman.nc")
        assert data["laser_nm"] == _LASER_NM, data["laser_nm"]
        assert data["broaden_ev"] == pytest.approx(float(width), rel=1e-5), \
            (data["broaden_ev"], width)
        assert (data["cut"].get("share"),
                {r["index_1based"]: r["raman_active"]
                 for r in data["modes"] if r["index_1based"] in _ON_MODES}) == (
            0.01, {m: m != together for m in _ON_MODES}), data["cut"]

    unexpected = [e for e in errors if _PLOTLY_HIDDEN_RESIZE not in e]
    assert unexpected == [], f"the page reported JS errors: {unexpected}"


def test_a_displacement_sweep_compares_every_stages_force_constants(unticked):
    """A displacement sweep (`engines/vibration.md` § 5.9), its record stamped
    by the run's clock: two stages --
    `freq` at the template's 0.04 Bohr and `freq_half` at 0.02 -- each one
    run in phases, each at a relaxed geometry; each stage's job writes its
    own spectrum; and `summarize task` compares them into
    `<label>.fc-sweep.json` at the root, naming each stage's files rather
    than copying them (I25), each stage's nudged atoms in SIESTA's
    numbering.  Before `freq_half` is launched the record lists it as
    pending, in its attempt's own words.

    `freq_half`'s result states the relaxation it took over as its own
    (§ 6.2: `enabled` true when the `relax` call "ran, or was taken over
    from the first stage of a displacement sweep", its `n_steps` from that
    relaxation record) and judges its reference geometry by the tolerance
    the first stage's run relaxed to, which that record carries (§ 5.5;
    2.58.0).

    MUTATIONS THIS MUST FAIL AGAINST: the second stage's record step not
    writing its own result at its run's root -- the summary then lists it
    failed, and compares nothing; a later stage's result whose relaxation
    steps are not the first stage's record's; a criterion read from the
    later stage's own deck, which states a tolerance of its own
    (:data:`FREQ_HALF_RELAX_FORCE_TOL`); the degenerate bend pair matched
    member by member, its overlap the turn the two stages' eigensolvers
    happened to choose rather than its span's, or its
    frequencies paired by that turn rather than rank for rank.
    """
    import json
    from molbuilder.siesta.vibration_phases import FC
    bundle = unticked.bundle
    early, rec, rec2 = (unticked.sweep[k]
                        for k in ("early", "record", "flagged"))
    assert [s["name"] for s in early["stages"]] == ["freq"], early["stages"]
    (waiting,) = early["pending"]
    assert (waiting["stage"], waiting["state"]) == ("freq_half", "pending"), \
        waiting
    assert early["failed"] == []
    # ...ITS ROW SAYS ITS STATE ONCE: the one sentence naming the run and
    # its state (`vibration_frames.no_result_words`), printed alone, never
    # after the state again (`displacement_sweep.row_words`).
    from molbuilder.spectra.displacement_sweep import sweep_table_text
    (row,) = [ln for ln in sweep_table_text(early).splitlines()
              if ln.strip().startswith("freq_half")]
    assert row.split() == ["freq_half", "pending", "--",
                           *waiting["detail"].split()], row
    assert (row.count(f"its state is {waiting['state']}") == 1
            and "holds no vibration result yet" in row), row

    half = _deck_of(unticked.call("freq_half", FC))
    assert _said(half, "FC.Displacement")[:1] == ["0.02"]
    # ONE RELAXATION FOR THE SWEEP (§ 5.9; `engines/vibration-siesta-run.md` § 6): `freq_half`'s run
    # took `freq`'s `relax` call over and ran none of its own -- its index
    # naming the call that computed it, the one record of it (its folder
    # holds no `.continued-from`), and its files named for `freq_half`, so
    # the run door finds its output.
    from molbuilder.runrecord import read_continued_from
    from molbuilder.runs import run_of
    from molbuilder.siesta.vibration_phases import RELAX
    (relax,) = [p for p in _index_of(unticked, "freq_half")["points"]
                if p["phase"] == RELAX]
    # `freq`'s run-0 computed it.
    assert relax["taken_from"] == unticked.call("freq", RELAX, 0) \
        .relative_to(unticked.bundle).as_posix(), relax
    assert relax["started"] is None, relax
    called = unticked.call("freq_half", RELAX)
    assert read_continued_from(called) is None, read_continued_from(called)
    assert run_of(called).stdout is not None, sorted(
        f.name for f in called.iterdir())
    a1, a2 = (_the_result(unticked, "freq"),
              _the_result(unticked, "freq_half"))
    for d in (a1, a2):
        assert d["phase_relaxation"] == "complete" and \
            d["relaxation"]["converged"] is True
    # THE LATER STAGE'S RELAXATION IS THE FIRST STAGE'S (§ 6.2, § 5.5):
    # its result states the relaxation `freq`'s run computed -- `enabled`,
    # that record's steps -- and its criterion is the tolerance that
    # record carries.
    (computed,) = [p for p in _index_of(unticked, "freq")["points"]
                   if p["phase"] == RELAX]
    record = computed["facts"]["relaxation"]
    assert a2["relaxation"]["enabled"] is True, a2["relaxation"]
    assert a2["relaxation"]["n_steps"] == record["n_steps"], (
        a2["relaxation"], record)
    # ITS FORCE CONSTANTS' MILESTONE SAYS THE TOLERANCE ITS RELAXATION RAN
    # TO (§ 5.5, *What the run's result writer judges*; the guard of 2.94.1): the record's,
    # never `freq_half`'s own, which its deck states.
    said = " ".join(told(unticked, "milestone", "freq_half"))
    assert f"(tol {float(record['force_tolerance_ev_ang']):g})" in said, said
    assert f"(tol {FREQ_HALF_RELAX_FORCE_TOL:g})" not in said, said
    # NAMED FOR THE RUN THAT COMPUTED IT (`model/parse.md` § 5b.1;
    # `job-system.md` § 5.4; the user, 2026-12-10: "The run that computed
    # it"): the record the later stage's result carries says `freq`'s run,
    # and so does the record the run door writes of the copied call's
    # output -- what the Results tab shows and a pair saved from it carries.
    assert (a2["relaxation"]["record"] or {}).get("said", "").startswith(
        f"Relaxed on SIESTA in {relax['taken_from']} "), a2["relaxation"]
    from molbuilder.projects import address
    from molbuilder.runs import view_of
    copied = run_of(called)
    door = (view_of(copied, output=copied.stdout).info or {}).get(
        "relaxation") or {}
    computed_in = run_of(unticked.call("freq", RELAX, 0))
    assert door.get("source") == address(computed_in.stdout), door
    assert a2["engine_metadata"]["reference_force_criterion_ev_ang"] == \
        record["force_tolerance_ev_ang"], (a2["engine_metadata"], record)

    assert rec["schema"] == "molbuilder/fc-displacement-sweep@2"
    assert rec["pending"] == [] and rec["failed"] == []  # every stage has one
    # STAMPED BY THE CLOCK every record of a run is (§ 5.9: UTC, to the
    # second, Z).
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
                        rec["generated_at"]), rec["generated_at"]
    # the Results tab offers only what the parse registry reads
    # (`model/parse.md` § 5.5): the record has its own reader
    from molbuilder.parse import detect
    kind = detect(str(bundle / "CO2.fc-sweep.json"))
    assert kind.name == "fc-sweep-json", kind
    assert kind.parse(bundle / "CO2.fc-sweep.json").schema == "fc-sweep/v2"
    assert [s["name"] for s in rec["stages"]] == ["freq", "freq_half"]
    # I25: each stage's files are NAMED where its run wrote them, and are its
    # own -- the record carries paths, not copies.
    for s in rec["stages"]:
        for key in ("spectrum", "fc_file"):
            assert (bundle / s[key]).is_file(), (key, s)
    for s in rec["stages"]:
        where = unticked.attempt(s["name"]).relative_to(bundle)
        assert Path(s["spectrum"]).parent == where, (s["spectrum"], where)
        assert Path(s["fc_file"]).parent == where / FC, (s["fc_file"], where)
    assert not list(bundle.glob("*.FC")) and not list(
        bundle.glob("*.spectra.json")), "the summary copied a stage's files"
    # the oxygens nudged, SIESTA's atoms 2 and 3 in the held-first deck
    assert [s["fc_range_engine_1based"] for s in rec["stages"]] == [[2, 3]] * 2
    # the displacement each stage USED, from its own spectrum
    d1, d2 = (s["fc_displacement_ang"] for s in rec["stages"])
    assert abs(d2 / d1 - 0.5) < 1e-6, (d1, d2)
    # WHAT THE LATER STAGE SETS OF ITS OWN, each in the catalogue's unit
    # (§ 5.9's `stages[]`): its displacement and its relaxation tolerance.
    from molbuilder.template import catalogue, one
    assert rec["stages"][1]["varies"] == {
        "fc_displacement": 0.02,
        "relax_force_tol": FREQ_HALF_RELAX_FORCE_TOL}
    assert rec["stages"][1]["varies_units"] == {
        "fc_displacement": "Bohr",
        "relax_force_tol": one(catalogue(), "relax_force_tol",
                               engine="siesta").unit}
    # every mode at both displacements, matched by shape -- the degenerate
    # bend pair, whose shapes are any two in their plane, matched as a set
    # and turned onto the reference stage's (§ 4.5, § 5.9), so its overlap
    # is whole as the stretches' are
    assert len(rec["modes"]) == 4
    for m in rec["modes"]:
        assert set(m["frequency_cm1"]) == {"freq", "freq_half"}
        assert m["spread_cm1"] == pytest.approx(
            abs(m["frequency_cm1"]["freq"] - m["frequency_cm1"]["freq_half"]))
        assert m["flagged"] is None
        assert min(m["overlap"].values()) > 0.999, m
    # THE BEND PAIR COMPARED RANK FOR RANK (§ 5.9): each bend row states, at
    # each stage, that stage's bend of its rank -- its own spectrum's.
    for stage in rec["stages"]:
        bends = sorted(m["frequency_cm1"] for m in json.loads(
            (bundle / stage["spectrum"]).read_text())["modes"][:2])
        assert [rec["modes"][k]["frequency_cm1"][stage["name"]]
                for k in (0, 1)] == bends, stage["name"]
    assert rec["tolerance_cm1"] is None
    (fc,) = rec["force_constants"]
    assert fc["against"] == "freq" and fc["max_abs_change_ev_ang2"] > 0.0
    assert len(rec2["modes"]) == 4 and all(
        m["flagged"] is True for m in rec2["modes"]), rec2["modes"]
    assert rec2["tolerance_cm1"] == 1e-6


def test_a_sweep_states_the_displacement_its_runs_computed_whatever_the_description_says_since(
        unticked, tmp_path_factory):
    """§ 5.9's `stages[]`: what a stage varies is each value *"its prep
    recorded ... the value its runs computed, never the description's value
    since"*; `job-system.md`, *Changed after it ran*: *"Whatever names what
    was computed reads prep's records or the runs, never the
    description"*.  On a copy of the sweep (`support.real_runs.copy_of`),
    `freq_half`'s displacement is changed in the description by hand after
    it ran -- the description is the person's to write, on Task setup or by
    hand -- and the sweep summarized again: its record still states the
    0.02 Bohr its runs computed.  THE SILENT FAILURE: the record naming the
    displacement the description says now beside force constants computed
    at another."""
    import json
    from molbuilder.task import of as task_of
    from support.road import description_with_overrides

    def changed_since(copy):
        task = description_with_overrides(
            copy.bundle, {"freq_half": {"fc_displacement": 0.03}})
        (copy.bundle / "task.json").write_text(json.dumps(task, indent=2))
        with road_at(copy.tree.parent, tmp_path_factory):
            typed(copy, "summarize", "summarize", "task")
    copy = copy_of(unticked, "freq-half-changed-since", changed_since)
    said = copy.said["summarize"]
    assert said.exit_code == 0, said.output
    rec = json.loads((copy.bundle / f"{task_of(copy.bundle).label}"
                                     f".fc-sweep.json").read_text())
    (half,) = [s for s in rec["stages"] if s["name"] == "freq_half"]
    assert half["varies"]["fc_displacement"] == 0.02, half["varies"]


@makes_a_real_run("module", "molbuilder-siesta")
def fc_unconverged(tmp_path_factory):
    """THE ROAD'S H2, STATED RELAXED, ITS FORCE-CONSTANT CALL'S SCF CAPPED
    (`execution/runs-of-points.md` § 1.3), on :data:`QUICK`'s mesh and
    basis: two SCF steps and SIESTA's own stop on an unconverged SCF off, so
    the call runs to its end unconverged and SIESTA exits 0 -- `freq`
    prepared and launched, waited on."""
    from support.real_runs import QUICK, prepped
    from support.road import H2, described, structure_saved
    with on_the_road(tmp_path_factory, "fc-unconverged") as tree:
        bundle = described(tree, "P/spectrum/H2",
                           structure=structure_saved(tree, H2), name="H2",
                           calculation="vibration",
                           execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, {
            "already_relaxed": True,
            **{k: QUICK[k] for k in ("mesh_cutoff", "basis_size",
                                     "pao_energy_shift")},
            "max_scf_iter": 2, "scf_must_converge": False})
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep freq", 1)
        typed(run, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
    return run


def test_a_force_constant_call_not_converged_is_not_done_and_the_run_fails(
        fc_unconverged):
    """`execution/runs-of-points.md` § 1.3: a call that ran to its end not
    converged where that counts -- a SIESTA vibration's `fc` -- is *not
    done*, never *failed*: it ran.  A vibration's run finishes only when
    every call is done (its result is built from them all), so the run
    fails, naming the call short of done in its own words -- in `status`
    and in the run's finish (`run-reports.md` § 2.9, *What a failed
    `finish` says*).

    THE SILENT FAILURE: a spectrum built on force constants from an
    unconverged SCF, passed as a finished run."""
    status = stage_status(fc_unconverged.bundle, "freq")
    fc, = [p for p in status.points if p["rel"] == "fc"]
    assert fc["converged"] is False and fc["state"] != "failed", fc
    assert status.state == "failed", (status.state, status.detail)
    said = "the force constants: not done -- finished, not converged (SCF NO)"
    assert said in (status.detail or ""), status.detail
    finish, = told(fc_unconverged, "finish", "freq")
    assert finish.startswith(f"failed ({said}"), finish


@makes_a_real_run("module", "molbuilder-siesta")
def two_geometries(tmp_path_factory):
    """THE ROAD'S H2 AS A SWEEP WHOSE SECOND STAGE RELAXED ON ITS OWN
    (`engines/vibration.md` § 5.9), on :data:`QUICK`'s settings -- one
    relaxation step, so the free atom ends where that step's forces put it:
    `freq` relaxed and measured; `freq_fine`, on a finer mesh, launched
    ``--cold``, relaxing on its own; the sweep summarized -- refused -- and
    whether that left a record; `freq_fine` launched again with the
    ``--from`` the refusal names, taking `freq`'s relaxation over; and the
    sweep summarized (``record``).  Each step written down by its name."""
    import json
    import re
    from molbuilder.task import of as task_of
    from support.real_runs import QUICK, prepped
    from support.road import H2, described, ladder_edited, structure_saved
    with on_the_road(tmp_path_factory, "two-geometries") as tree:
        bundle = described(tree, "P/spectrum/H2",
                           structure=structure_saved(tree, H2), name="H2",
                           calculation="vibration",
                           execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, {k: QUICK[k] for k in (
            "mesh_cutoff", "basis_size", "pao_energy_shift", "max_scf_iter",
            "relax_steps")})
        run = RealRun(tree=tree, bundle=bundle)
        record = bundle / f"{task_of(bundle).label}.fc-sweep.json"
        prepped(run, "prep freq", 1)
        taken(run, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
        assert ladder_edited({"added": [{
            "name": "freq_fine",
            "overrides": {"mesh_cutoff": 2 * QUICK["mesh_cutoff"]}}]}, bundle)
        prepped(run, "prep freq_fine", stages=("freq_fine",))
        taken(run, "launch freq_fine cold", "launch", "task", "--stage",
              "freq_fine", "--cold", "--mode", "direct", "--foreground",
              "--yes")
        refused = typed(run, "summarize two geometries", "summarize", "task")
        run.sweep["recorded when refused"] = record.exists()
        way_out = re.search(r"--from\s+(\S+)", refused.output)
        assert way_out, refused.output
        taken(run, "launch freq_fine from freq", "launch", "task", "--stage",
              "freq_fine", "--from", way_out.group(1), "--mode", "direct",
              "--foreground", "--yes")
        taken(run, "summarize one geometry", "summarize", "task")
        run.sweep["record"] = json.loads(record.read_text())
    return run


def test_a_sweep_measured_at_two_geometries_is_refused_and_its_way_out_runs(
        two_geometries):
    """`engines/vibration.md` § 5.9: a sweep across stages that were measured
    at different geometries is refused by name, with how far an atom moved
    between them -- a relaxation's change reported as the displacement's
    would be a wrong answer that looks right -- its way out the later stage
    launched again with ``--from`` naming the reference stage's run, whose
    relaxation it takes over; then the sweep is summarized.  Here the later
    stage relaxed on its own (launched ``--cold``) on a finer mesh.

    THE SILENT FAILURE: the mesh's effect on the geometry reported as the
    force constants' convergence -- `summarize` writing the record, every
    number in it plausible."""
    run = two_geometries
    refused = run.said["summarize two geometries"]
    assert refused.exit_code != 0, refused.output
    for words in ("'freq'", "'freq_fine'", "different geometries",
                  "an atom moved", "--from"):
        assert words in refused.output, (words, refused.output)
    assert run.sweep["recorded when refused"] is False, (
        "a refused sweep wrote its record")
    record = run.sweep["record"]
    assert [s["name"] for s in record["stages"]] == ["freq", "freq_fine"]
    assert not record["failed"] and not record["pending"], record


@makes_a_real_run("module", "molbuilder-siesta")
def stopped(real_co2_vibration, tmp_path_factory):
    """THE PERSON STOPS THE RUN ONCE ITS FORCE CONSTANTS AND ITS FIRST
    OPTICAL CALL ENDED (`engines/vibration-siesta-run.md` § 6): a copy of the
    shared run's calculation (`support.real_runs.copy_of`), `freq` launched
    again cold in the background -- a launch's default (`job-system.md`
    § 6.0) -- so run-1 relaxes and takes its force constants anew; once
    `jobset status` reads an optical call of run-1 done and run-1's index
    lists the next one started, its engine's output there -- so the plugins
    its job runs once a call's end is written, which add that call to the
    run's result, are over (an optical call takes some 25 s here) -- the run
    stopped with the line that launch printed and let end; the run as
    the stop left it kept -- its status (``stopped``) and its index
    (``stopped_index``) -- and, once that call was done, the Raman view a
    script read of run-1 while it went (``raman_going``,
    `postprocess.raman_view` at 633 nm, which writes nothing).  Each road
    launched after the stop is a copy of this one."""
    from molbuilder.siesta.vibration_phases import OPTICAL
    from support.road import until

    def stop(c):
        with road_at(c.tree.parent, tmp_path_factory):
            run1 = c.attempt("freq", 1).name
            launched = taken(c, "launch freq cold", "launch", "task",
                             "--stage", "freq", "--mode", "direct", "--yes",
                             "--cold")

            def one_done_and_the_next_started():
                # RUN-1'S CALLS, by the done rule launch takes them over by
                # -- the status door -- and the next call's start, its index.
                s = stage_status(c.bundle, "freq")
                if s.attempt != run1:
                    return False          # run-1 not opened yet
                done = {p["call"] for p in s.points
                        if p["phase"] == OPTICAL and p["done"]}
                if not done:
                    return False
                index = _index_of(c, "freq", 1)
                return any(r["phase"] == OPTICAL and r.get("started")
                           and r["facts"]["name"] not in done
                           and any((c.attempt("freq", 1) / r["rel"]).glob(
                               "*.out"))
                           for r in index["points"])
            until(one_done_and_the_next_started, within=900,
                   what="an optical call of run-1 done, the next started")
            from molbuilder.postprocess import raman_view
            c.raman_going = raman_view(c.attempt("freq", 1),
                                       laser_nm=633.0).to_wire()
            stopped_by_its_line(c, "stop as its launch said", launched)
            c.stopped = stage_status(c.bundle, "freq")
            c.stopped_index = _index_of(c, "freq", 1)
    return copy_of(real_co2_vibration, "stopped", stop)


@makes_a_real_run("module", "molbuilder-siesta")
def stopped_after_fc(stopped, tmp_path_factory):
    """THE STOPPED RUN LAUNCHED AGAIN (:func:`stopped`): a copy of it, `freq`
    launched again warm, in the foreground -- run-2 -- the stop's status and
    index kept beside it."""

    def warm(c):
        c.stopped, c.stopped_index = stopped.stopped, stopped.stopped_index
        with road_at(c.tree.parent, tmp_path_factory):
            typed(c, "launch freq warm", "launch", "task", "--stage",
                  "freq", "--mode", "direct", "--foreground", "--yes")
    return copy_of(stopped, "warm", warm)


def test_launched_again_warm_after_a_stop_runs_only_the_optical_calls(
        stopped_after_fc, tmp_path, monkeypatch, web_client):
    """LAUNCHED AGAIN WARM after the person stopped the run once its force
    constants and its first optical call ended (`engines/vibration-siesta-run.md`
    § 6): run-2 takes over, from run-1 -- the run that computed
    them -- the relaxation, the force constants and every optical call
    run-1 finished, each call's index entry naming run-1's (`taken_from`,
    the one record), as `jobset status` reads it, its start and end
    run-1's, so none ran again; it runs the optical calls run-1
    left unfinished, from the coordinates run-1's force constants planned,
    and nothing else -- the launch says so in its words; `status` counts
    the calls taken over; the run reports as one run (`start` once,
    `finish` once); and its result and data file are whole
    (:func:`_the_optical_record`), each frame computed where it was --
    run-1's for a frame taken over -- with no force-constant call of its
    own, the record of each optical call stands on the one it took over.
    The stopped run read back first: run-1 *failed*, no `finish` sent, the
    calls its walk never started *not run* (`run-reports.md` § 2.4;
    `runs-of-points.md` § 4.5); and what each run continues from -- run-2
    from run-1, whose calls it took over, run-1, launched cold, from
    nothing (`runs-of-points.md` § 3, *What the run continues from*).  The
    export's steps file states each call of run-2 taken over from run-1's
    (`taken_from`, `model/datafiles.md` § 9.5) or, walked here, started from
    a call of its own run (`started_from`), none continued from; and the
    Results tab's Run panel says run-2's force constants *Taken over from*
    run-1's (`web/results.md` § 3a).

    MUTATIONS THIS MUST FAIL AGAINST: a walk stopped by the person read
    *running* for ever, or its never-started calls counted failed; a run
    of points' launch record naming no run it took calls from, or naming
    one at a cold launch; launch not taking a done call over
    (the relaxation runs again: its start is run-2's); a done optical call
    walked again; an optical call's record step reading what only a run
    that took its own force constants writes (the run then fails); the
    take-over naming the run it copied from rather than the one that
    computed the call; a taken-over frame's data file row naming its call
    folder rather than its run."""
    from molbuilder.siesta.vibration_phases import FC, OPTICAL, RELAX
    run = stopped_after_fc
    # THE PREMISE, by the status door launch decides by: the stop landed
    # once the force constants and at least one optical call were done,
    # and before every optical call was.
    ended = {p["call"]: p for p in run.stopped.points}
    assert ended[RELAX]["done"] and ended[FC]["done"], run.stopped.points
    finished = {p["call"] for p in run.stopped.points
                if p["phase"] == OPTICAL and p["done"]}
    assert 0 < len(finished) < len(_RUN_CALLS), run.stopped.points
    # THE STOPPED RUN, READ BACK as the stop left it (`run-reports.md`
    # § 2.4: "a walk stopped by the person, or killed, sends no `finish`,
    # and the run door reads the run failed"; `runs-of-points.md` § 4.5:
    # a call the ended walk never started reads *not run*, never failed --
    # by the one word every printer says a point by, `runpoints.state_word`).
    from molbuilder.runpoints import state_word
    assert run.stopped.state == "failed", (run.stopped.state,
                                           run.stopped.detail)
    assert "finish" not in notified(run, "freq", n=1), \
        notified(run, "freq", n=1)
    started = {r["facts"]["name"] for r in run.stopped_index["points"]
               if r.get("started")}
    never = [p for p in run.stopped.points if p["call"] not in started]
    assert never, ("the stop left no call unstarted", run.stopped.points)
    assert {state_word(p) for p in never} == {"not run"}, never
    before = {r["facts"]["name"]: r for r in run.stopped_index["points"]}
    said = run.said["launch freq warm"]
    assert said.exit_code == 0, said.output
    run1_said = run.attempt("freq", 1).relative_to(run.bundle).as_posix()
    assert ("takes over the relaxation, the force constants, the "
            "equilibrium" in said.output
            and f"from {run1_said}; runs the calls planned by the force "
                f"constants, in run-2/optical/ "
                f"({len(_OPTICAL_CALLS) - len(finished)} not done, its "
                f"pick choosing which run)"
            in said.output), \
        said.output
    status, _folder = _the_run(run, n=2)
    n, ran = len(_OPTICAL_CALLS), len(_RUN_CALLS)
    assert status.detail == (f"relax taken over · fc taken over · optical "
                             f"{ran} of {n} done ({len(finished)} taken "
                             f"over, {n - ran} left out)"), status.detail
    run1 = run.attempt("freq", 1).relative_to(run.bundle).as_posix()
    run2 = run.attempt("freq", 2).relative_to(run.bundle).as_posix()
    # WHAT EACH RUN CONTINUES FROM (`runs-of-points.md` § 3: "only where
    # it takes something from it ... That is its launch record's
    # `continued_from` (`run.json`), the run's one record of it"; "Cold,
    # nothing is taken over"): run-2, which took run-1's calls over, from
    # run-1 -- its launch record through the status door and through its
    # reader -- and run-1, launched cold, from nothing.
    from molbuilder.runrecord import read_continued_from
    assert status.launch["continued_from"] == run1, status.launch
    assert str(read_continued_from(run.attempt("freq", 2))) == run1
    assert run.stopped.launch["continued_from"] is None, run.stopped.launch
    index = {r["facts"]["name"]: r for r in _index_of(run, n=2)["points"]}
    for p in status.points:
        name = p["call"]
        taken = p["phase"] in (RELAX, FC) or name in finished
        rel = f"{run1}/{p['phase']}" + (f"/{name}" if p["phase"] == OPTICAL
                                         else "")
        # WHERE IT CAME FROM, as `status` reads it: taken over, the call
        # that computed it (its run index's `taken_from`); an optical call
        # walked again, started from the force constants' call in this run,
        # whose `.DM` the loop step copies in -- its `.continued-from`,
        # recorded by launch as it opened the call again
        # (`runs-of-points.md` § 1.2, *start*; § 3, op. 6).
        assert p["taken_from"] == (rel if taken else None), p
        assert p["started_from"] == (
            f"{run2}/{FC}" if p["phase"] == OPTICAL and not taken
            else None), p
        assert index[name].get("taken_from") == (rel if taken else None), \
            index[name]
        if taken:
            # A CALL TAKEN OVER keeps what its computing run knew of it --
            # its facts -- and no stamp: it did not run in this run
            # (`execution/runs-of-points.md` § 2.3).
            assert (index[name]["started"], index[name]["ended"]) == (
                None, None), index[name]
            assert index[name]["facts"] == before[name]["facts"], \
                (index[name], before[name])
    # THE CALLS TAKEN OVER LEAVE NO RECORD STEP OF THIS RUN, so no
    # milestone; its finish counts the run as the status door does.
    assert notified(run, "freq", n=2) == ["start", "finish"]
    finish, = told(run, "finish", "freq", n=2)
    assert f"| the run: {status.detail} |" in finish, finish
    d, _data, _calls = _the_optical_record(
        run, n=2, computed_in={name: (run1 if name in finished else run2)
                               for name in _RUN_CALLS})
    _common_assertions(d, optical=True)
    # THE EXPORT'S STEPS FILE, and the Run panel.
    from conftest import point_the_one_door_at
    from molbuilder.postprocess import read_steps_data
    from molbuilder.task import of as task_of
    from support.road import jobset
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    exported = jobset("export", "--bundle", run.bundle, "--format", "netcdf",
                      "--to", tmp_path)
    assert exported.exit_code == 0, exported.output
    label = task_of(run.bundle).label
    rows = read_steps_data(tmp_path / f"{label}.vibration-netcdf"
                           / f"{label}.steps.nc")["groups"]["runs"]["variables"]
    calls = {name: said for name, *said in zip(
        rows["run"]["data"], rows["taken_from"]["data"],
        rows["continued_from"]["data"], rows["started_from"]["data"])
        if name.startswith(f"{run2}/")
        and name.rsplit("/", 1)[-1] in {RELAX, FC, *_RUN_CALLS}}
    assert len(calls) == 2 + len(_RUN_CALLS), calls
    for name, (was, continued, began) in calls.items():
        below = name[len(run2) + 1:]
        over = not below.startswith(f"{OPTICAL}/") \
            or below.rsplit("/", 1)[-1] in finished
        assert was == (f"{run1}/{below}" if over else ""), (name, was)
        assert not continued, (name, continued)
        assert bool(began) is not over and (
            over or began.startswith(f"{run2}/")), (name, began)
    got = web_client.get("/api/results/dir", query_string={
        "path": str(run.attempt("freq", 2) / FC)})
    assert got.status_code == 200, got.get_json()
    launch = got.get_json()["record"]["computation"]["launch"]
    assert launch.get("taken_over_from") == f"{run1}/{FC}", launch


def test_a_call_the_stop_killed_says_it_was_stopped_in_its_session_log(
        stopped):
    """`execution/running-a-job.md` § 2.0a, *The signals and the exit
    trap*: a call running when the person stops the run is stopped by a
    signal, and the run script's one handler logs the signal in the call's
    session log -- one of the signals that stop a run, named there
    (`runwrap._STOPPING_SIGNALS`) -- and writes no conclusion marker: a
    forced stop is told by the monitor, never as an end of the script's
    own (§ 4.2).  The call is the one run-1's index
    lists started and never ended when the person stopped the run
    (:func:`stopped`).

    THE SILENT FAILURE: a killed call with nothing of its stop in its
    session log -- the line written through the log's tee, which the stop
    takes with it (the 2026-10-08 road walk) -- or a marker reading the
    kill as an end of its own."""
    from molbuilder.runfiles import ROLE_CONCLUDED
    from molbuilder.runs import run_of
    from molbuilder.runwrap import _STOPPING_SIGNALS
    killed = [r["facts"]["name"] for r in stopped.stopped_index["points"]
              if r.get("started") and not r.get("ended")]
    assert len(killed) == 1, stopped.stopped_index["points"]
    rel, = [p["rel"] for p in stopped.stopped.points
            if p["call"] == killed[0]]
    call = run_of(stopped.attempt("freq", 1) / rel)
    assert call.session_log is not None, sorted(
        p.name for p in call.folder.iterdir())
    lines = call.session_log.read_text(errors="replace").splitlines()
    assert any(f"SIG{s}" in ln for ln in lines for s in _STOPPING_SIGNALS), \
        lines[-20:]
    assert call.file(ROLE_CONCLUDED) is None, call.file(ROLE_CONCLUDED)


def test_an_older_runs_result_shows_its_stages_newest_run(
        stopped, web_client, monkeypatch):
    """A result of a stage's older run must show that stage's weight column
    for its newest run, or the person reads modes done that the newest run
    has not run (`web/spectra.md` § 3.4: "Each column speaks of its stage's
    newest run, on any of the stage's results").  Run-0's result loaded
    while run-1 -- launched cold, stopped after its equilibrium, one call
    killed (:func:`stopped`) -- is the newest: one column, `freq`, of
    run-1; no mode done, as run-1 computed none; each mode's state its
    calls' words as `jobset status` says them (the killed call's its own),
    the stretches placed as a launch again runs them -- *next*, then *2* --
    and the bends, at *Raman for*'s weight 0, *off*."""
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runpoints import state_word
    from molbuilder.runs import on_label_at
    from molbuilder.siesta.vibration_phases import OPTICAL
    from support.pages import spectra_served
    served = spectra_served(web_client, monkeypatch,
                            on_label_at(stopped.attempt("freq", 0),
                                        ROLE_SPECTRA))
    stages = served["raman_weights"]["stages"]
    assert [(s["stage"], s["run"]) for s in stages] == [
        ("freq", stopped.attempt("freq", 1).name)], served["raman_weights"]
    words = {}
    for p in stopped.stopped.points:
        if p["phase"] == OPTICAL and p["call"] != _OPTICAL_CALLS[0]:
            mode = _EVERY_MODE[(int(p["call"][1:]) - 1) // 2]
            words.setdefault(mode, set()).add(state_word(p))
    states = {m["index_1based"]: m["state"] for m in stages[0]["modes"]}
    assert "done" not in states.values(), stages[0]["modes"]
    for mode, said in words.items():
        assert states[mode] in said, (mode, said, stages[0]["modes"])
    assert {m["index_1based"]: m["place"] for m in stages[0]["modes"]} == {
        1: "off", 2: "off", 3: "next", 4: "2"}, stages[0]["modes"]


def _raman_line(answer) -> str:
    """The run summary's Raman line, by the shipped `_ramanRouteLabel`
    (`support.spectra_page.readers`), fed the load's ``answer`` as the page
    holds it: its results, the run beside them and where each phase
    stands."""
    import json
    from support.node_esm import run_node
    from support.spectra_page import readers
    return run_node([], f"""
        const state = {{ fileState: {{
            results: {json.dumps(answer["results"])},
            run: {json.dumps(answer["run"])},
            phases: {json.dumps(answer["phases"])} }} }};
        """ + readers() + """
        console.log(JSON.stringify(
            _ramanRouteLabel(state.fileState.results)));
    """)


def test_a_stopped_run_says_its_calls_and_its_raman_line_as_its_run_answers(
        stopped, web_client, monkeypatch):
    """A SIESTA vibration stopped in its optical calls must say each mode's
    sides, and its Raman line, as the run's calls and state answer them --
    never *not ended* or *running* kept from what its files held when the
    job last wrote them (`execution/running-a-job.md` § 4.2;
    `engines/vibration-raman.md` § 2; `web/spectra.md` § 3.3).  Run-1
    launched cold and stopped once an optical call was done
    (:func:`stopped`): while it ran, a script's view said each mode *not
    ended*; stopped, the load's view says each mode the first of its two
    calls' words as `jobset status` says them -- *failed* for the killed
    call's mode, *not run* for the rest -- its Raman line ends *; its run:
    failed* and the run's detail (`job.its_run_words`, the load's
    ``run.its_run_words``), its phase indicator's Raman dot says *empty*,
    never underway, its run not running (`engines/vibration.md` § 4.9),
    and the sentence under the mode positions says no mode on has both of
    its sides done, never *yet* (`web/spectra.md` § 2); run-0, finished, older, says its own calls -- the stretches
    *finished* with strengths, the bends *left out* -- and its Raman line
    no run state.

    AND NOTHING HAS TO BE RUN BY HAND to see what it holds
    (`execution/monitor-plugins.md` § 7): the result at its root has its
    four modes, and the spectrum of exactly the calls the stop read done;
    its ladder row says the modes; `jobset status`, the ladder and Task
    setup open no finished optical call's folder but the two § 7 allows;
    and each point's state as they show it is the one its own files give
    (`continuation.read_points`) -- the killed call's and the never-started
    ones' among them."""
    from molbuilder import calculation
    from molbuilder.jobset.continuation import points_shown, read_points
    from molbuilder.jobset.runstatus import ladder_view
    from molbuilder.parse.dirs.job import status_words
    from molbuilder.sidecars.spectra import parse_spectra_json
    from support.pages import points_opened
    from support.road import folder_answer, jobset
    from support.spectra_page import PARTIAL
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runpoints import state_word
    from molbuilder.runs import on_label_at
    from molbuilder.siesta.vibration_phases import MODE_STATE_ORDER, OPTICAL
    from support.pages import spectra_answered
    from support.spectra_page import page_says

    def modes(view):
        return {m["index_1based"]: m for m in view["modes"]}

    # (1) WHILE IT RAN: a side with no result yet is *not ended*.
    going = modes(stopped.raman_going)
    assert {m["state"] for m in going.values()} == {"not ended"}, going

    # (2) STOPPED: each mode its two calls' words, as `status` says them.
    words = {}
    for p in stopped.stopped.points:
        if p["phase"] == OPTICAL and p.get("mode") is not None:
            words.setdefault(int(p["mode"]), []).append(state_word(p))
    expect = {m: ("finished" if all(w == "done" for w in said) else
                  next(w for w in MODE_STATE_ORDER if w in said))
              for m, said in words.items()}
    answer = spectra_answered(web_client, monkeypatch,
                              on_label_at(stopped.attempt("freq", 1),
                                          ROLE_SPECTRA),
                              raman={"laser_nm": 633})
    said = modes(answer["results"]["raman"])
    assert {m: said[m]["state"] for m in said} == expect, (said, words)
    assert "not ended" not in {m["state"] for m in said.values()}, said
    run = answer["run"]
    assert run["state"] == "failed" and run["detail"], run
    line = _raman_line(answer)
    assert line.endswith("; its run: " + status_words("failed",
                                                      run["detail"])), line
    assert "running" not in line and "empty" not in line, line
    partial = web_client.get(PARTIAL).get_data(as_text=True)
    page = page_says(answer, partial)
    dot = page["dots"]["raman"]
    assert (dot["className"], dot["title"]) == (
        "spectra-phase-dot spectra-phase-empty", "raman: empty"), dot
    assert "; no mode on has both of its sides done." in page["sentence"], \
        page["sentence"]
    # ITS RESULT, as its job left it: the modes, and the calls done.
    run1 = stopped.attempt("freq", 1)
    assert len(parse_spectra_json(on_label_at(run1, ROLE_SPECTRA)).modes) \
        == len(_EVERY_MODE)
    done = {p["rel"] for p in stopped.stopped.points
            if p["phase"] == OPTICAL and p["done"]}
    assert done and set(_spectra_held(run1)) == done, done
    # EACH VIEW, and the calls' folders it opened.  The relaxation and the
    # force constants are prepared on their own, so the ladder compares
    # their decks with their check reports (`web/results.md` § 2.4).
    calc = calculation.open(stopped.bundle)
    views = {
        "status": lambda: jobset("status", "--bundle", stopped.bundle),
        "ladder": lambda: ladder_view(calculation.open(stopped.bundle)),
        "task setup": lambda: folder_answer(web_client, stopped.bundle)}
    for name, ask in views.items():
        opened, got = points_opened(run1, ask)
        assert len({rel for rel in opened
                    if rel.startswith(f"{OPTICAL}/")}) <= 2, (name, opened)
        if name == "ladder":
            row, = [r for r in got["stages"] if r["name"] == "freq"]
            assert row["result_line"] == f"{len(_EVERY_MODE)} modes", row
    def states(read):
        return [(p["rel"], p["state"], p["done"], state_word(p))
                for p in read(calc, "freq", run1).rows]
    assert states(points_shown) == states(read_points)

    # (3) AN OLDER RUN, FINISHED: its own run's calls, never the newest's.
    older = spectra_answered(web_client, monkeypatch,
                             on_label_at(stopped.attempt("freq", 0),
                                         ROLE_SPECTRA),
                             raman={"laser_nm": 633})
    said = modes(older["results"]["raman"])
    assert {m: said[m]["state"] for m in said} == {
        1: "left out", 2: "left out", 3: "finished", 4: "finished"}, said
    assert all(said[m]["strength_laser_a4_amu"] is not None
               for m in _ON_MODES), said
    assert older["run"]["state"] == "finished", older["run"]
    line = _raman_line(older)
    assert "its run" not in line, line


# ---- A force-constant call continued over runs (`engines/vibration-siesta-run.md` § 6)

def _fc_blocks(call) -> int:
    """THE MOVEMENTS SIESTA FINISHED in the force-constant call ``call``:
    the blocks of its own `.FC`, one row per atom each, after its header
    line (`Src/fc`, `ofc.f90`) -- read as the engine wrote it, so a premise
    holds on any release; 0 before the file is there."""
    fc = next(Path(call).glob(f"*{SIESTA_FC}"), None)
    if fc is None:
        return 0
    rows = [ln for ln in fc.read_text().splitlines()[1:] if ln.strip()]
    return len(rows) // len(CO2["elements"])


#: A free atom's movements, each a block of `.FC` (`Src/fc`): x, y, z, each
#: side.
_FC_MOVES = range(6)


@makes_a_real_run("module", "molbuilder-siesta")
def continued_fc(tmp_path_factory):
    """A FORCE-CONSTANT CALL STOPPED BEFORE ITS END AND CONTINUED OVER RUNS
    (`engines/vibration-siesta-run.md` § 6): the road's CO2 stated relaxed at
    350 K -- ticked's force-constant deck -- with its optical calls,
    prepared once; run-0 left in the background and stopped by its line
    once its `.FC` holds 8 movements -- the first oxygen whole, the second
    begun; run-1 launched again warm, stopped once its own `.FC` holds 2 --
    the second oxygen begun again, none whole; run-2 launched again warm,
    stopped once its force constants are done and an optical call started;
    run-3 launched again warm in the foreground, taking the force constants
    over, to its end.  `jobset status` before each launch again is kept
    (``before``), each stopped run as the status door read it after its
    stop (``after``), and the movements its `.FC` holds (``blocks``)."""
    from molbuilder.siesta.vibration_phases import FC, OPTICAL
    from support.road import until
    with on_the_road(tmp_path_factory, "continued-fc") as tree:
        run = RealRun(tree=tree, bundle=co2_vibration(tree, optical=True,
                                                     info=NOTES))
        set_by_the_person(run.bundle, {"already_relaxed": True,
                                       "temperature_K": 350.0})
        prepped(run, "prep freq", stages=("freq",))
        run.before, run.after, run.blocks = {}, {}, {}

        def launched_and_stopped(n, holds, what):
            if n:
                run.before[n] = taken(run, f"status before run-{n}",
                                      "status").output
            launched = taken(run, f"launch run-{n}", "launch", "task",
                             "--stage", "freq", "--mode", "direct", "--yes")
            until(holds, within=900, what=what)
            stopped_by_its_line(run, f"stop run-{n}", launched)
            run.after[n] = stage_status(run.bundle, "freq")
            run.blocks[n] = _fc_blocks(run.call("freq", FC, n))

        def done_and_an_optical_call_started():
            status = stage_status(run.bundle, "freq")
            if status.attempt != run.attempt("freq", 2).name or not any(
                    p["phase"] == FC and p["done"] for p in status.points):
                return False
            return any(r["phase"] == OPTICAL and r.get("started")
                       for r in _index_of(run, "freq", 2)["points"])
        launched_and_stopped(
            0, lambda: _fc_blocks(run.call("freq", FC, 0)) >= 8,
            "run-0's force constants 8 movements on")
        launched_and_stopped(
            1, lambda: _fc_blocks(run.call("freq", FC, 1)) >= 2,
            "run-1's force constants 2 movements on")
        launched_and_stopped(2, done_and_an_optical_call_started,
                             "run-2's force constants done, an optical "
                             "call started")
        run.before[3] = taken(run, "status before run-3", "status").output
        taken(run, "launch run-3", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
    return run


def _premise_of(run):
    """THE STOPS LANDED WHERE THE ROAD NEEDS THEM (:func:`continued_fc`):
    run-0 stopped in the second oxygen, after the first whole; run-1 in it
    again, before it was whole -- ``(b0, j)``, each run's movements."""
    b0, j = run.blocks[0], run.blocks[1]
    assert 8 <= b0 <= 11, f"run-0 stopped after {b0} movements"
    assert 1 <= j <= 5, f"run-1 stopped after {j} movements"
    return b0, j


@pytest.mark.parametrize("n", [1, 2], ids=["from run-0", "from run-1"])
def test_a_force_constant_call_launched_again_goes_on_at_its_first_atom_not_whole(
        continued_fc, n):
    """`engines/vibration-siesta-run.md` § 6 (*where it goes on is launch's
    decision*; the person, 2026-12-22: "there is no reason why we cannot
    continue a fc calculation from one of the designed movement"): a
    force-constant call stopped before its end, launched again warm, goes on
    at the first free atom its runs did not finish whole -- launch writes
    that `FC.First` into the new run's copy of the deck, `FC.Last` as
    prepared, and hands it its last run's files -- and launch's walk line
    and `status` before it say how far it got in one set of words: run-1
    from run-0, which finished the first oxygen and stopped in the second;
    run-2 from run-1, which finished none, so the first oxygen is still
    run-0's (`execution/job-system.md` § 5.4, the words row;
    `runs-of-points.md` § 2.2, `continues_at`).  The run's folder still
    reads its own deck as current (`engine_input`, `FC.First` set aside).
    THE SILENT FAILURE (to 2.115.4): the call walked from its start again,
    every SCF of the atoms finished paid twice -- some 97 h on the
    person's junction past a 72 h limit, never done."""
    from molbuilder.runrecord import read_continued_from
    from molbuilder.siesta.vibration_phases import FC
    from molbuilder.task import of as task_of
    run = continued_fc
    b0, j = _premise_of(run)
    again = {1: b0 - len(_FC_MOVES), 2: j}[n]
    deck = _deck_of(run.call("freq", FC, n))
    assert (_said(deck, "FC.First"), _said(deck, "FC.Last")) == (
        ["3"], ["3"]), (_said(deck, "FC.First"), _said(deck, "FC.Last"))
    moves = (f"{again} movement runs again" if again == 1
             else f"{again} movements run again")
    words = (f"1 of 2 free atoms done, goes on at SIESTA's atom 3 -- the "
             f"stopped atom's {moves}")
    label = task_of(run.bundle).label
    launched = " ".join(run.said[f"launch run-{n}"].output.split())
    assert (f"runs the force constants (from run-{n - 1}/fc: {label}.XV, "
            f"{label}.DM; {words})") in launched, launched
    status = " ".join(run.before[n].split())
    assert (f"the force constants, not done, continuing from it: "
            f"{words}") in status, status
    freq = run.attempt("freq").parent.relative_to(run.bundle).as_posix()
    assert str(read_continued_from(run.call("freq", FC, n))) == \
        f"{freq}/run-{n - 1}/fc"
    assert deck[2].current is True



def test_a_force_constant_call_continued_over_runs_gives_the_result_one_run_gives(
        continued_fc, ticked):
    """`engines/vibration-siesta-run.md` § 6 (*why the parts join exactly*;
    the person, 2026-12-22: "the next optical calculation would correctly
    combine them?"): a force-constant call computed over three runs -- run-0
    the first oxygen whole, run-1 none, run-2 the second -- and taken over
    by run-3 gives the result one run gives: run-3's spectrum is whole, its
    optical calls planned on it and recorded (`engines/vibration-siesta-run.md` § 8), its range
    the call's -- SIESTA's atoms 2 to 3, the deck it cites its first run's
    -- and its force constants those of the call one run computed at the
    same geometry and deck (ticked's), each within what the SCF's own
    tolerance moves a force, ε_H/(a₀·δ), so each frequency within what that
    moves an eigenvalue (Weyl's inequality).  THE SILENT FAILURES: the
    result read from the last run's `.FC` alone, its first oxygen's rows
    missing, refused, or another run's; the stopped atom's movements read
    twice."""
    from molbuilder.constants import (BOHR_ANGSTROM,
                                      CM1_PER_SQRT_HARTREE_BOHR2_AMU,
                                      HARTREE_EV)
    from molbuilder.persist import sha256_of
    from molbuilder.runrecord import read_continued_from
    from molbuilder.siesta.vibration_phases import FC, OPTICAL
    run = continued_fc
    _premise_of(run)
    freq = run.attempt("freq").parent.relative_to(run.bundle).as_posix()
    for n in (1, 2):
        assert str(read_continued_from(run.call("freq", FC, n))) == \
            f"{freq}/run-{n - 1}/fc"
    finished = {p["call"] for p in run.after[2].points
                if p["phase"] == OPTICAL and p["done"]}
    d, _data, _calls = _the_optical_record(run, n=3, computed_in={
        name: f"{freq}/run-{2 if name in finished else 3}"
        for name in _RUN_CALLS})
    _common_assertions(d, optical=True)
    meta = d["engine_metadata"]
    assert meta["fc_range_engine_1based"] == [2, 3], meta
    deck = _deck_of(run.call("freq", FC, 0))
    assert d["config"]["deck"]["sha256"] == sha256_of(deck[2].deck)
    assert d["config"]["deck"]["keywords"]["FC.First"] == "2", \
        d["config"]["deck"]["keywords"]
    one = _the_result(ticked)
    tol_ev = float((_said(deck, "SCF.H.Tolerance") or ["1e-3"])[0])
    delta_bohr = meta["fc_displacement_ang"] / BOHR_ANGSTROM
    tol = tol_ev / HARTREE_EV / delta_bohr          # Eh/Bohr², a₀ = 1 Bohr
    got = np.asarray(d["hessian_eh_per_bohr2"])
    want = np.asarray(one["hessian_eh_per_bohr2"])
    assert np.abs(got - want).max() <= tol, (np.abs(got - want).max(), tol)
    masses = np.asarray(d["equilibrium"]["masses_amu"])
    m_min = masses[d["free_atom_idxs"]].min()
    n = 3 * len(d["free_atom_idxs"])
    for a, b in zip(d["modes"], one["modes"]):
        nu = b["frequency_cm1"]
        bound = CM1_PER_SQRT_HARTREE_BOHR2_AMU ** 2 * n * tol / (m_min * 2 * nu)
        assert abs(a["frequency_cm1"] - nu) <= bound, (a, b, bound)


def test_a_force_constant_call_continued_over_runs_reads_each_steps_charges_on_the_persons_atoms(
        continued_fc):
    """`runs.StepsTable` and `engines/vibration-siesta-run.md` § 6 (the
    person, 2026-12-27: "the user should always get the correct original
    index once result is done"): the force-constant call computed over runs
    and taken over by run-3, read by a script -- its steps joined from
    run-0's and run-2's calls -- states each step's charges as the result
    states them for the same atoms.  THE SILENT FAILURE: a later run's steps
    joined in the order its deck ran them, the carbon's charge on an oxygen
    from the first step it gave."""
    from molbuilder.postprocess import read_spectra_data, read_steps
    from molbuilder.siesta.vibration_phases import FC
    result = read_spectra_data(
        next(continued_fc.attempt("freq", 3).glob("*.spectra.nc")))
    steps = read_steps(continued_fc.call("freq", FC, 3))
    for name, rows in result["partial_charges"]["charges_e"].items():
        assert len(rows) == 13, (name, len(rows))
        np.testing.assert_allclose(steps.charges_e[name][:len(rows)], rows)


#: WHAT EACH RUN OF THE CALL SHOWS (`web/trajectory.md` § 4; `engines/
#: vibration-postprocessing.md` § 7): (the fixture, its run, the runs
#: before it its steps come from -- the status line's sentence, ``None``
#: for a call read in its own run alone).
_WHOLE_CALL = {
    "run-0, stopped in the call": ("continued_fc", 0, None),
    "run-1, stopped before an atom was whole": (
        "continued_fc", 1, "steps 0–6 from {freq}/run-0/fc; the rest this "
                           "run's"),
    "run-2, the call done": (
        "continued_fc", 2, "steps 0–6 from {freq}/run-0/fc; the rest this "
                           "run's"),
    "run-3, the call taken over": (
        "continued_fc", 3, "steps 0–6 from {freq}/run-0/fc, 7–12 from "
                           "{freq}/run-2/fc"),
    "a call one run made whole, taken over": ("stopped_after_fc", 2, None),
}


@pytest.mark.parametrize("case", list(_WHOLE_CALL))
def test_a_force_constant_call_continued_over_runs_is_shown_whole(
        case, ticked, request, monkeypatch, tmp_path):
    """`web/trajectory.md` § 4 (the person, 2026-12-22: "for fc calculation,
    all position and the fc calculation for each movement of atoms should
    show up in the result tab"): a force-constant call continued over runs,
    opened in a later run, shows the whole call, numbered as one run's --
    the steps its force constants are read from in the runs before it, then
    every movement of the run opened, the one it stopped inside among them
    -- the watch route's frames (`/api/watch/load`) and a notebook's
    `read_steps` alike, the status line's sentence naming the runs they
    came from (`parts_said`; in `read_steps`' ``said``), the run's output
    read as its folder is; each run shows the call up to itself, run-0 its
    own steps; a call one run made whole shows its own, with no such
    sentence; the steps file `jobset export` writes keeps each run's own
    steps (`engines/vibration-postprocessing.md` § 7, § 9).  On the Results
    tab, run-1's status line says the sentence as sent.  THE SILENT FAILURE
    (to 2.115.4): run-1 showing its own few movements alone, the call's
    first oxygen nowhere a person looks."""
    from molbuilder.postprocess import read_steps, read_steps_data
    from molbuilder.runs import run_of
    from molbuilder.siesta.vibration_phases import FC
    from molbuilder.task import of as task_of
    from support.road import jobset
    which, n, parts = _WHOLE_CALL[case]
    run = request.getfixturevalue(which)
    folder = run.call("freq", FC, n)
    freq = run.attempt("freq").parent.relative_to(run.bundle).as_posix()
    said = parts.format(freq=freq) if parts else None
    alone = _watched(ticked.call("freq", FC), ticked, monkeypatch)
    one = (len(alone["data"]["frames"]),
           read_steps(ticked.call("freq", FC)).positions_ang.shape[0])
    if which == "continued_fc":
        b0, j = _premise_of(run)
        reference = len(_FC_MOVES) + 1      # run-0's: its reference, an atom
        frames, steps, own = {
            0: (b0 + 2, b0 + 1, b0 + 1),
            1: (reference + j + 1, reference + j, 1 + j),
            2: (*one, reference),
            3: (*one, reference)}[n]
    else:
        frames, steps, own = (*one, one[1])
    body = _watched(folder, run, monkeypatch)
    assert len(body["data"]["frames"]) == frames, len(body["data"]["frames"])
    assert body.get("parts_said") == said, body.get("parts_said")
    if which == "continued_fc" and n < 2:
        assert body["run"]["state"] == "failed", body["run"]   # *Stopped*
    got = read_steps(folder)
    assert got.positions_ang.shape[0] == steps, got.positions_ang.shape
    assert (said in got.said) if said else not any(
        w.startswith("steps 0") for w in got.said), got.said
    assert np.array_equal(read_steps(run_of(folder).stdout).positions_ang,
                          got.positions_ang)
    if which == "continued_fc" and n >= 2:
        # THE CALL ONE RUN COMPUTED AT THE SAME GEOMETRY: the same movements.
        assert np.allclose(
            [[a[1:] for a in f] for f in body["data"]["frames"]],
            [[a[1:] for a in f] for f in alone["data"]["frames"]],
            atol=1e-6)
    exported = jobset("export", "--bundle", run.bundle, "--format", "netcdf",
                      "--to", tmp_path)
    assert exported.exit_code == 0, exported.output
    label = task_of(run.bundle).label
    data = read_steps_data(tmp_path / f"{label}.vibration-netcdf"
                           / f"{label}.steps.nc")["groups"]["steps"][
                               "variables"]
    rel = folder.relative_to(run.bundle).as_posix()
    assert [str(r) for r in data["run_of_step"]["data"]].count(rel) == own
    if which == "continued_fc" and n == 1:
        from conftest import point_the_one_door_at
        from support.sidebar import results_on
        page = request.getfixturevalue("page")
        app_at = request.getfixturevalue("app_at")
        # THE SERVER'S TREE POINTED AGAIN at the run's: the server fixture
        # points it at its own as it starts.
        point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
        results_on(page, app_at, folder)
        expect(page.locator("#trajectory-status")).to_contain_text(said)


def _watched(folder, run, monkeypatch) -> dict:
    """The run's output in ``folder`` loaded by the watch route
    (`/api/watch/load`), its projects tree the one door's."""
    from conftest import point_the_one_door_at
    from molbuilder.runs import run_of
    from support.road import served
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    body = served().post("/api/watch/load", json={
        "path": str(run_of(folder).stdout)}).get_json()
    assert body["ok"] is True, body
    return body


@makes_a_real_run("module", "molbuilder-siesta")
def stopped_in_fc(real_co2_vibration, tmp_path_factory):
    """A FORCE-CONSTANT CALL STOPPED BEFORE IT FINISHED AN ATOM: a copy of
    the shared run's calculation, `freq` launched again cold in the
    background, stopped by its line once run-1's force-constant call has
    begun -- its index stamps it started and its output is there -- its
    relaxation done; then `jobset status` and a launch again's dry run,
    each written down, and the stopped run as the status door read it
    (``after``), with the movements its `.FC` holds (``blocks``)."""
    from molbuilder.siesta.vibration_phases import FC
    from support.road import until

    def stop(c):
        with road_at(c.tree.parent, tmp_path_factory):
            launched = taken(c, "launch freq cold", "launch", "task",
                             "--stage", "freq", "--mode", "direct", "--yes",
                             "--cold")
            fc = c.call("freq", FC, 1)

            def begun():
                if not c.attempt("freq", 1).is_dir():
                    return False
                index = _index_of(c, "freq", 1)
                return (any(r["phase"] == FC and r.get("started")
                            for r in index["points"])
                        and any(fc.glob("*.out")))
            until(begun, within=900, what="run-1's force constants begun")
            stopped_by_its_line(c, "stop in the force constants", launched)
            c.after = stage_status(c.bundle, "freq")
            c.blocks = _fc_blocks(fc)
            taken(c, "status", "status")
            taken(c, "launch again, dry", "launch", "task", "--stage", "freq",
                  "--mode", "direct", "--dry-run")
    return copy_of(real_co2_vibration, "stopped-in-fc", stop)


def test_a_force_constant_call_that_finished_no_atom_starts_over_and_says_why(
        stopped_in_fc):
    """`execution/job-system.md` § 5.4 (*a run left nothing to go on from*,
    the one definition) and `engines/vibration-siesta-run.md` § 6: a run
    whose relaxation is done and whose force-constant call stopped before
    it finished a free atom whole left something -- its relaxation, taken
    over -- so a launch again is launched as it always is, the force
    constants walked from their start, their reason said after the
    start: *the force constants, not done, start over -- 01_freq/run-1
    finished none of them* -- in `status` and on launch's own line, never
    *left nothing to go on from*.  (the person, 2026-12-22: "if run-0 did
    not finish anything, then say it ... what matters is run-1 knows what's
    next".)  THE SILENT FAILURE: the call handed its own files and walked
    as if it went on, or the run said to have left nothing, its relaxation
    run again."""
    from molbuilder.siesta.vibration_phases import FC, RELAX
    run = stopped_in_fc
    ended = {p["call"]: p for p in run.after.points}
    assert ended[RELAX]["done"] and not ended[FC]["done"], run.after.points
    assert run.blocks < len(_FC_MOVES), run.blocks
    run1 = run.attempt("freq", 1).relative_to(run.bundle).as_posix()
    reason = (f"the force constants, not done, start over -- {run1} "
              f"finished none of them")
    status = " ".join(run.said["status"].output.split())
    assert reason in status and "left nothing" not in status, status
    from molbuilder.task import of as task_of
    label = task_of(run.bundle).label
    dry = " ".join(run.said["launch again, dry"].output.split())
    assert "takes over the relaxation" in dry and f"from {run1}" in dry, dry
    assert (f"runs the force constants (from the relaxation's {label}.DM; "
            f"{reason})") in dry, dry
    assert "left nothing" not in dry, dry
    assert not run.attempt("freq", 2).exists()


@makes_a_real_run("module", "molbuilder-siesta")
def failed_parts(stopped, tmp_path_factory):
    """THE STOPPED RUN LAUNCHED AGAIN UNDER A WALL ALREADY PASSED
    (:func:`stopped`): a copy of it, its run card given a wall of 20 s
    (`execution.time`, `job-request.md`), prepared again for that job
    request -- what it computes kept (`job-system.md`, *The states*) --
    and `freq` launched again warm, in the foreground: run-2 takes over
    what run-1 finished, and each optical call it runs is told what is left
    of the run's wall, so SIESTA stops at its first check
    (`running-a-job.md` § 3.6; `siesta.md` § 8.9) -- every call it runs
    ending alike, not done."""
    from support.road import read_request, write_request

    def walled(c):
        request = read_request(c.bundle)
        request["execution"] = {**request.get("execution", {}),
                                "time": "00:00:20"}
        write_request(c.bundle, request)
        with road_at(c.tree.parent, tmp_path_factory):
            prepped(c, "prep freq for the wall", 1)
            typed(c, "launch freq warm", "launch", "task", "--stage",
                  "freq", "--mode", "direct", "--foreground", "--yes")
    return copy_of(stopped, "walled", walled)


def test_a_failed_part_is_said_at_once_and_once_per_reason(failed_parts):
    """`run-reports.md` § 2.9: a call that ends short of done while the run
    has calls left to run is said at once -- the call by its own word, why,
    and the run's count, which counts it failed -- and a later call failing
    for the same reason is not said again; the finish names the first call
    short of done and how many are, its count the failed calls.
    On the real engine: every optical call of a run launched under a wall
    already passed stops at once, alike -- its log saying what a launch
    again does with the point, and its state the engine's own words for
    the stop (`running-a-job.md` § 3.5, § 3.6).

    THE SILENT FAILURES: a run's failed call never reported until its
    finish, hours later; a run whose calls all fail alike -- its wall
    reached, a file missing -- sending one message per call; and a finish
    naming one failed call of many, its count nowhere; a count that says
    "1 of 5" without saying whether the other 4 failed or wait."""
    from molbuilder.runpoints import rows_of
    from molbuilder.siesta.vibration_phases import OPTICAL
    run = failed_parts
    rows = rows_of(_index_of(run, n=2), run.attempt("freq", 2))
    optical = [r for r in rows if r["phase"] == OPTICAL]
    taken = [r for r in optical if r["taken_from"]]
    # THE CALLS RUN-2 RAN -- the bends' left out, never run (`engines/vibration-raman.md` § 3).
    ran = sorted((r for r in optical if not r["taken_from"]
                  and r["ended_at"] is not None),
                 key=lambda r: r["ended_at"])
    left_out = [r for r in optical if r["state"] == "left out"]
    assert len(left_out) == len(_OPTICAL_CALLS) - len(_RUN_CALLS), optical
    # THE PREMISE, by the one done rule: run-2 ran two calls or more, and
    # each ended not done for the one reason.
    assert len(ran) >= 2, rows
    assert not any(r["done"] for r in ran), ran
    assert len({r["why"] for r in ran}) == 1, ran
    sent = notified(run, "freq", n=2)
    assert sent[0] == "start" and sent[-1] == "finish", sent
    assert sent.count("part_failed") == 1, sent
    # ...the wall's warning, which a member monitor may send once before
    # its call stops, the only other word.
    assert set(sent) <= {"start", "wall_near", "part_failed", "finish"}, sent
    assert sent.count("wall_near") <= 1, sent
    first = ran[0]
    # THE WALLED CALL'S OWN LOG says it stopped at its wall and, in place of
    # what a launch again will do for a single run, what it does with a
    # point of a run of points (`running-a-job.md` § 3.6: *stopped at its
    # wall* in place of *what a launch again will do*; § 3.5's row *a point
    # of a run of points*: "*this point failed: a launch again takes the
    # run's points done over and* ... runs it again from its start") -- an
    # optical call runs again (`engines/vibration-siesta-run.md` § 6).
    # MUTATIONS THIS MUST FAIL AGAINST: the wall line composed without the
    # member flag (a single run's *launch the stage again to continue
    # warm*); an optical call's relaunch said as *continues*.
    from molbuilder.runs import run_of
    walled = run_of(run.attempt("freq", 2) / first["rel"]).session_log
    walled_log = walled.read_text(errors="replace")
    at_wall = next((ln.split("stopped at its time limit: ", 1)[1]
                    for ln in walled_log.splitlines()
                    if "stopped at its time limit: " in ln), None)
    assert at_wall is not None, walled_log[-1500:]
    assert at_wall.startswith(
        "this point failed: a launch again takes the run's points done "
        "over and "), at_wall
    assert "again from its start" in at_wall.split(" -- ")[0], at_wall
    # THE ENGINE'S OWN WORDS FOR ITS STOP, the first walled call's state as
    # `jobset status` reads it -- the one whose folder it opens, every other
    # one's its index's (`execution/monitor-plugins.md` § 7)
    # (`running-a-job.md` § 3.6, *What you see of
    # the wall*: "*failed* -- `stopped before its end: OUT_OF_TIME: Time is
    # up.`"; 2.65.1: the ending keeps SIESTA's own line).  THE SILENT
    # FAILURE: a call stopped at its wall read as an SCF failure, or failed
    # with no cause named.
    status = stage_status(run.bundle, "freq")
    assert status.attempt == run.attempt("freq", 2).name, status.attempt
    why = {r["rel"]: r["why"] for r in ran}
    failed, *others = [p for p in status.points if p["rel"] in why]
    assert failed["state"] == "failed", failed
    assert (failed["detail"].startswith("stopped before its end: ")
            and failed["detail"].endswith("OUT_OF_TIME: Time is up.")), failed
    assert [(p["state"], p["detail"]) for p in others] == [
        ("failed", why[p["rel"]]) for p in others], others
    said, = told(run, "part_failed", "freq", n=2)
    head = (f"running ({first['words']}: failed -- {first['why']}) | the "
            f"run: relax taken over · fc taken over · optical {len(taken)} of "
            f"{len(optical)} done ({len(taken)} taken over, 1 failed) · next ")
    assert said.startswith(head), said
    # ...the next call one still to run, in its own words, its mode's
    # weight -- on with no line, *Raman for*'s 1 -- and the modes on left
    # (`engines/vibration-raman.md` § 3.1, item 5).
    assert any(said[len(head):].startswith(f"{r['words']} (weight 1) · ")
               for r in rows if not r["done"] and r["rel"] != first["rel"]), \
        said
    # THE FINISH: the first short of done and how many, the calls left out
    # never among them (`runs-of-points.md` § 1.2, rule 7), its count
    # saying them.
    counted = [r for r in rows if r["state"] != "left out"]
    left = [r for r in counted if not r["done"]]
    finish, = told(run, "finish", "freq", n=2)
    assert finish.startswith(
        f"failed ({left[0]['words']}: failed -- {left[0]['why']}; "
        f"{len(left)} of {len(counted)} calls short of done) | the run: "
        f"relax taken over · fc taken over · optical {len(taken)} of "
        f"{len(optical)} done ({len(taken)} taken over, {len(ran)} "
        f"failed, {len(left_out)} left out) |"), finish


@makes_a_real_run("module", "molbuilder-siesta")
def taken_twice(failed_parts, tmp_path_factory):
    """THE WALLED RUN LAUNCHED AGAIN WARM (:func:`failed_parts`): a copy of
    it, `freq` launched warm once more, in the foreground -- run-3, which
    takes over the calls run-2 itself took over from run-1, and runs again,
    under the same wall, the ones run-2 ran."""

    def again(c):
        with road_at(c.tree.parent, tmp_path_factory):
            typed(c, "launch freq warm again", "launch", "task", "--stage",
                  "freq", "--mode", "direct", "--foreground", "--yes")
    return copy_of(failed_parts, "taken-twice", again)


def test_a_call_taken_over_twice_names_the_run_that_computed_it(
        taken_twice):
    """A CALL TAKEN OVER FROM A RUN THAT ITSELF TOOK IT OVER
    (`execution/runs-of-points.md` § 3, op. 3; § 2.3 `taken_from`: "its
    folder in the run that computed it ..., one hop"): run-3, launched warm
    after run-2 took run-1's done calls over, takes them over in its turn,
    and each one's record names run-1's folder -- where it was computed --
    never run-2's, which only copied it: its index entry, and its row as
    `jobset status` reads it (*taken over from*).

    THE SILENT FAILURE: a chain of warm launches pointing each reused
    calculation at the run before, which holds only a copy -- the Run
    panel's *Taken over from* and the run's record leading the person to a
    folder that never computed it.

    MUTATION THIS MUST FAIL AGAINST: the take-over naming the run it copied
    from (the one hop dropped)."""
    run = taken_twice
    run1 = run.attempt("freq", 1).relative_to(run.bundle).as_posix()
    run2 = run.attempt("freq", 2).relative_to(run.bundle).as_posix()
    index2 = {r["facts"]["name"]: r for r in _index_of(run, n=2)["points"]}
    index3 = {r["facts"]["name"]: r for r in _index_of(run, n=3)["points"]}
    # THE PREMISE: run-2 took calls over from run-1 (the relaxation, the
    # force constants, the optical calls run-1 finished), and run-3 is the
    # stage's newest run.
    twice = sorted(name for name, r in index2.items() if r.get("taken_from"))
    assert twice, index2
    status = stage_status(run.bundle, "freq")
    assert status.attempt == run.attempt("freq", 3).name, status.attempt
    came = {p["call"]: p["taken_from"] for p in status.points}
    for name in twice:
        computed = index2[name]["taken_from"]
        assert computed.startswith(f"{run1}/"), index2[name]
        assert index3[name].get("taken_from") == computed, (
            name, index3[name], computed)
        assert came[name] == computed, (name, came[name], computed)
    # NONE OF RUN-3'S CALLS names run-2, which computed nothing done.
    assert not [r for r in index3.values()
                if (r.get("taken_from") or "").startswith(f"{run2}/")], \
        index3


def _as_an_earlier_job_left_it(run: Path) -> None:
    """THE RUN AT ``run`` AS AN EARLIER MOLBUILDER'S JOB LEAVES IT: no
    result at its root, as a job that wrote its result only at its end
    leaves it; no table of plugins, no summary and no lock, which its job
    knew nothing of; and each call's copy of the job's bundle an earlier
    molbuilder's, as a run launched before an upgrade holds (a stand-in
    that refuses to run)."""
    from molbuilder.runfiles import (PLUGINS_FILE, ROLE_OPTICAL,
                                     ROLE_SPECTRA, ROLE_SPECTRA_DATA,
                                     ROLE_SUMMARY, ROLE_SUMMARY_LOCK,
                                     VIBRATION_BUNDLE, find_by_role)
    from molbuilder.runs import on_label_at
    for role in (ROLE_SPECTRA, ROLE_SPECTRA_DATA, ROLE_OPTICAL):
        found = on_label_at(run, role)
        if found is not None:
            found.unlink()
    for role in (ROLE_SUMMARY, ROLE_SUMMARY_LOCK):
        for found in find_by_role(run, role):
            Path(found).unlink()
    (run / PLUGINS_FILE).unlink()
    for older in run.rglob(VIBRATION_BUNDLE):
        older.write_text("raise SystemExit('an earlier molbuilder')\n")


def _consolidated(stopped, tmp_path_factory, name: str, left, rebuilt):
    """THE STOPPED RUN (:func:`stopped`) LEFT WITHOUT ITS RESULT AND REBUILT:
    a copy of it, run-1 changed by ``left(run1)``; on its road, its stage's
    folder as the Results tab's folder door answers it (``view``), every
    file of run-1's calls by its bytes' hash (``calls``) and the
    calculation's ladder (``ladder_before``, `runstatus.ladder_view`); then
    ``rebuilt(copy, run1)``, which makes the result again, its words kept
    under ``said``; and the calls hashed and the ladder read again
    (``calls_after``, ``ladder``).  ``written``: what the job itself had
    written in ``stopped``."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.runstatus import ladder_view
    from molbuilder.persist import sha256_of
    from support.road import served

    def calls(run1):
        return {f.relative_to(run1).as_posix(): sha256_of(f)
                for f in sorted(run1.rglob("*"))
                if f.is_file() and f.parent != run1}

    def consolidate(c):
        c.stopped = stopped.stopped
        c.written = _what_it_holds(stopped.attempt("freq", 1))
        run1 = c.attempt("freq", 1)
        left(run1)
        with road_at(c.tree.parent, tmp_path_factory):
            c.view = served().get("/api/results/dir?path=" + str(
                run1.parent.resolve())).get_json().get("stage") or {}
            c.calls = calls(run1)
            c.ladder_before = ladder_view(open_calculation(c.bundle))
            rebuilt(c, run1)
            c.calls_after = calls(run1)
            c.ladder = ladder_view(open_calculation(c.bundle))
    return copy_of(stopped, name, consolidate)


def _what_it_holds(run: Path):
    """What the result at ``run``'s root says: its modes' frequencies, and
    each optical call's spectrum by the call's place."""
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.sidecars.spectra import parse_spectra_json
    return ([m.frequency_cm1 for m in parse_spectra_json(
                on_label_at(run, ROLE_SPECTRA)).modes],
            _spectra_held(run))


@makes_a_real_run("module", "molbuilder-siesta")
def consolidated_as_an_earlier_job_left_it(stopped, tmp_path_factory):
    """The stopped run AS AN EARLIER MOLBUILDER'S JOB LEAVES IT
    (:func:`_as_an_earlier_job_left_it`), rebuilt by the `jobset
    consolidate` line its stage's folder names (``line``), typed as named
    (:func:`_consolidated`)."""
    import shlex
    from support.road import TYPED, jobset

    def typed_as_named(c, run1):
        found = re.search(rf"({TYPED} jobset consolidate .*?) writes it",
                          c.view.get("no_result") or "")
        c.line = found.group(1) if found else None
        if c.line is not None:
            done = jobset(*shlex.split(c.line)[len(shlex.split(TYPED)) + 1:])
            assert done.exit_code == 0, done.output
            c.said["consolidate"] = done.output
    return _consolidated(stopped, tmp_path_factory, "consolidated-earlier",
                         _as_an_earlier_job_left_it, typed_as_named)


@makes_a_real_run("module", "molbuilder-siesta")
def consolidated_as_its_job_left_it(stopped, tmp_path_factory):
    """The stopped run AS ITS JOB LEFT IT, ITS TWO RESULT FILES GONE -- its
    lock still naming that job, which has ended (``keeper``), its summary
    as it stood (``facts``) -- rebuilt by the Results tab's *Rebuild*
    (:func:`_consolidated`), its summary's facts read again after
    (``facts_after``)."""
    from molbuilder import run_plugins
    from molbuilder.runfiles import ROLE_OPTICAL, ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.road import served

    def without_its_result(run1):
        for role in (ROLE_SPECTRA, ROLE_OPTICAL):
            on_label_at(run1, role).unlink()

    def by_the_page(c, run1):
        c.keeper = run_plugins.keeper(run1)
        c.facts = run_plugins.read_summary(run1).facts
        got = served().post("/api/results/rebuild",
                            json={"path": str(run1.parent.resolve())})
        assert got.status_code == 200, got.get_json()
        c.said["consolidate"] = got.get_json()["line"]
        c.facts_after = run_plugins.read_summary(run1).facts
    return _consolidated(stopped, tmp_path_factory, "consolidated-own",
                         without_its_result, by_the_page)


@pytest.mark.parametrize("left", ["as its job left it",
                                  "as an earlier molbuilder's job left it"])
def test_consolidate_writes_a_stopped_runs_result_from_its_calls(
        left, request):
    """A run that holds no result at its root must name `jobset
    consolidate`, and that command must write the result from the run's own
    files, as the run stands, touching no call's file -- or a run stopped at
    its wall has no definite way to be read (`execution/job-system.md` § 5.3,
    *The definite rule*; `execution/monitor-plugins.md` § 6).  Run-1 stopped
    in its optical calls, its result gone, in two states: AS ITS JOB LEFT IT,
    its lock naming a job that has ended, so the *Rebuild* button goes on
    without asking, and its summary ends with the facts it had; AS AN EARLIER
    MOLBUILDER'S JOB LEFT IT, with no plugin table, no summary and no lock,
    and the job's own program refusing to run, where the line its stage's
    folder names is typed, and there is still no summary and no lock after.
    In both the folder opens nothing and says why (`web/results.md` § 2.4) --
    the ladder's row too, where no summary holds the result's facts -- and
    the result then holds what the job itself
    had written: the same modes, the same calls, the same spectra.

    THE SILENT FAILURE: a stopped run of hours whose result the person can
    read only by launching it again."""
    import shlex
    from molbuilder import run_plugins
    from molbuilder.persist import sha256_of
    from molbuilder.runfiles import (ROLE_OPTICAL, ROLE_SPECTRA, ROLE_SUMMARY,
                                     ROLE_SUMMARY_LOCK, find_by_role)
    from molbuilder.runs import on_label_at
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.siesta.vibration_phases import OPTICAL
    from molbuilder.spectra.results import (PHASE_COMPLETE, PHASE_EMPTY,
                                            ROUTE_OPTICAL)
    earlier = left == "as an earlier molbuilder's job left it"
    c = request.getfixturevalue(
        "consolidated_as_an_earlier_job_left_it" if earlier
        else "consolidated_as_its_job_left_it")
    run1 = c.attempt("freq", 1)
    if not earlier:
        # THE PREMISE: the lock is the stopped job's.
        assert c.keeper is not None and c.stopped.state == "failed", c.keeper
    # (a) ITS STAGE'S FOLDER AND ITS LADDER ROW: the newest run, nothing
    # opened, the line named for this calculation and this stage.
    assert (c.view.get("run"), c.view.get("opens")) == (
        str(run1.resolve()), None), c.view
    assert "jobset consolidate" in c.view["no_result"], c.view
    if earlier:
        (before,) = [s for s in c.ladder_before["stages"]
                     if s["name"] == "freq"]
        assert (before["result_line"], before["no_result"]) == (
            None, c.view["no_result"]), before
        words = shlex.split(c.line)
        assert words[words.index("--stage") + 1] == "freq", c.line
        assert words[words.index("--bundle") + 1] == \
            c.bundle.relative_to(c.tree).as_posix(), c.line
    # (b) REBUILT: the stage's line answered, as the ladder reads it after.
    (row,) = [s for s in c.ladder["stages"] if s["name"] == "freq"]
    assert row["result_line"] and row["no_result"] is None, row
    assert row["result_line"] in c.said["consolidate"], (
        row, c.said["consolidate"])
    # (c) ITS PHASES: the relaxation whole, the Raman asked and not whole.
    result = parse_spectra_json(on_label_at(run1, ROLE_SPECTRA))
    assert (result.phase_relaxation, result.phase_raman,
            result.raman_route) == (PHASE_COMPLETE, PHASE_EMPTY,
                                    ROUTE_OPTICAL), result
    # ...and it cites the data file made with it.
    data = on_label_at(run1, ROLE_OPTICAL)
    assert (result.optical["data_file"], result.optical["data_sha256"]) == (
        data.name, sha256_of(data)), result.optical
    # (d) WHAT THE JOB ITSELF HAD WRITTEN, from exactly the calls the stop
    # read done.
    modes, spectra = _what_it_holds(run1)
    was_modes, was = c.written
    assert modes == pytest.approx(was_modes, abs=1e-6)
    done = {p["rel"] for p in c.stopped.points
            if p["phase"] == OPTICAL and p["done"]}
    assert done and set(spectra) == set(was) == done, (spectra, was, done)
    for call in done:
        np.testing.assert_allclose(spectra[call], was[call], rtol=1e-6)
    # (e) ITS SUMMARY AND ITS LOCK.
    if earlier:
        assert run_plugins.table_of(run1) is None
        assert not [*find_by_role(run1, ROLE_SUMMARY),
                    *find_by_role(run1, ROLE_SUMMARY_LOCK)]
    else:
        assert c.facts and c.facts_after == c.facts, (c.facts, c.facts_after)
    # (f) NO FILE OF A CALL CHANGED.
    assert c.calls_after == c.calls


@makes_a_real_run("module", "molbuilder-siesta")
def fixed_spin_raman(tmp_path_factory):
    """O2 IN ITS TRIPLET GROUND STATE, STATED RELAXED, ITS TWO UNPAIRED
    ELECTRONS STATED under unrestricted spin -- `Spin.Fix`, so SIESTA holds
    the count and prints a Fermi level for each channel (`engines/siesta.md`
    § 5); seven electrons up, five down, so each channel has one to place
    (SIESTA cannot place a Fermi level in a channel holding none: an H2+
    stopped on "Fermid: Iteration has not converged") -- one oxygen held, as
    the road's H2 holds one hydrogen; its Raman asked for the stretch
    (:data:`support.real_runs.CO2_OPTICAL`'s range), on :data:`QUICK`'s
    mesh and basis: `freq` prepared and launched, waited on."""
    from support.real_runs import CO2_OPTICAL, QUICK, prepped
    from support.road import described, structure_saved
    o2 = {"elements": ["O", "O"],
          "positions": [[5.0, 5.0, 5.0], [5.0, 5.0, 6.21]],
          "regions": {"frozen_atoms": [0]}, "cell": [10.0, 10.0, 10.0]}
    with on_the_road(tmp_path_factory, "fixed-spin-raman") as tree:
        bundle = described(tree, "P/spectrum/O2",
                           structure=structure_saved(tree, o2), name="O2",
                           calculation="vibration",
                           execution={"mpi_np": 1, "omp_threads": 1})
        set_by_the_person(bundle, {
            "already_relaxed": True,
            "spin_treatment": "unrestricted", "unpaired_electrons": 2,
            **CO2_OPTICAL,
            **{k: QUICK[k] for k in ("mesh_cutoff", "basis_size",
                                     "pao_energy_shift", "max_scf_iter")}})
        run = RealRun(tree=tree, bundle=bundle)
        prepped(run, "prep freq", 1)
        taken(run, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
    return run


def test_a_fixed_spin_optical_call_keeps_each_channels_fermi_level(
        fixed_spin_raman):
    """`engines/vibration-siesta-run.md` § 8 (`fermi_level_ev(frame, spin)`:
    "each channel's own (Ef_up, Ef_dn) under Spin.Fix, else the one Ef
    they share"): a run whose count SIESTA holds -- O2's triplet, seven
    electrons up and five down -- keeps, for each optical call, the two
    levels SIESTA printed on its last SCF row, as SIESTA's reader reads
    them, one a channel; and the two differ.

    THE SILENT FAILURE: one level written for both channels of a run whose
    channels hold different numbers of electrons, or the two read swapped
    -- a channel's spectrum placed against the other channel's Fermi
    level."""
    from molbuilder.parse.engines.siesta_reader import read_output
    from molbuilder.runfiles import ROLE_OPTICAL
    from molbuilder.runs import on_label_at, run_of
    from molbuilder.spectra.optical_data import read_optical_data
    folder = fixed_spin_raman.attempt("freq")
    path = on_label_at(folder, ROLE_OPTICAL)
    assert path is not None, sorted(p.name for p in folder.iterdir())
    data = read_optical_data(path)
    assert len(data["spin"]) == 2 and data["frames"], data
    for f in data["frames"]:
        steps = [s for s in read_output(run_of(folder / f["call"]).stdout)
                 .finish()["steps"] if s.get("coords")]
        last = steps[-1]["scf_history"][-1]
        printed = [last["ef_up"], last["ef_dn"]]
        # THE CHANNELS IN THEIR ORDER, by the physics, not by the reader:
        # seven electrons up, five down, so the up channel fills higher and
        # its Fermi level lies above the down channel's -- a reader that
        # swapped the two columns fails here, whatever it then writes.
        assert printed[0] > printed[1], (f["call"], printed)
        assert np.allclose(f["fermi_level_ev"], printed), (
            f["call"], f["fermi_level_ev"], printed)


def test_a_fixed_spin_raman_is_warned_at_prep(fixed_spin_raman):
    """`engines/vibration.md` § 5.8 (*a held spin count*;
    `engines/vibration-raman.md` § 2, *A held spin count*; the person,
    2026-12-26: "add the note"): O2's triplet held with Raman on is warned
    at its prep, once, that the Raman peak heights may be wrong.  THE
    SILENT FAILURE: a held-count Raman run prepared and paid for with
    nothing saying its strengths rest on a Fermi level SIESTA never set."""
    said = fixed_spin_raman.said["prep freq"].output
    lines = [ln for ln in said.splitlines()
             if "[config.unpaired_electrons]" in ln
             and ln.lstrip().lower().startswith("warn")]
    assert len(lines) == 1, said
    assert "Raman peak heights may be wrong" in " ".join(said.split()), said


def test_a_fixed_spin_vibrations_steps_keep_each_channels_fermi_level(
        fixed_spin_raman, tmp_path, monkeypatch):
    """`model/datafiles.md` § 9.0.6: under `Spin.Fix` SIESTA prints each
    channel's own Fermi level on every SCF row and none they share -- O2's
    triplet, seven electrons up and five down.  The vibration's steps file
    keeps both on every row it holds, the shared column NaN; each optical
    call's last row holds the two levels its optical calls' file states for
    the call (§ 9.3, `fermi_level_ev(frame, spin)`).

    THE SILENT FAILURE: the two levels dropped from every row and the shared
    column NaN with no word -- a fixed-spin run's SCF read as stating no
    Fermi level."""
    from conftest import point_the_one_door_at
    from molbuilder.postprocess import read_steps_data
    from molbuilder.runfiles import ROLE_OPTICAL
    from molbuilder.runs import on_label_at
    from molbuilder.spectra.optical_data import read_optical_data
    from molbuilder.task import of as task_of
    from support.road import jobset
    run = fixed_spin_raman
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    said = jobset("export", "--bundle", run.bundle, "--format", "netcdf",
                  "--to", tmp_path)
    assert said.exit_code == 0, said.output
    label = task_of(run.bundle).label
    data = read_steps_data(
        tmp_path / f"{label}.vibration-netcdf" / f"{label}.steps.nc")
    scf = {k: v["data"] for k, v in
           data["groups"]["steps/scf"]["variables"].items()}
    counts = scf["scf_cycles"]
    assert (counts > 0).any(), counts
    for k in np.flatnonzero(counts > 0):
        n = counts[k]
        assert np.isfinite(scf["scf_fermi_level_up_ev"][k, :n]).all(), k
        assert np.isfinite(scf["scf_fermi_level_down_ev"][k, :n]).all(), k
        assert np.isnan(scf["scf_fermi_level_ev"][k, :n]).all(), k
    folder = run.attempt("freq")
    calls = read_optical_data(on_label_at(folder, ROLE_OPTICAL))
    assert calls["frames"], calls
    for f in calls["frames"]:
        name = (folder / f["call"]).relative_to(run.bundle).as_posix()
        k = np.flatnonzero(np.asarray(scf["run_of_step"]) == name)[-1]
        n = counts[k]
        np.testing.assert_allclose(
            [scf["scf_fermi_level_up_ev"][k, n - 1],
             scf["scf_fermi_level_down_ev"][k, n - 1]],
            f["fermi_level_ev"], err_msg=name)


def test_a_script_reads_a_steps_charges_on_the_persons_atoms(real_co2_vibration):
    """`runs.StepsTable`: the force-constant call, whose atoms SIESTA ran held
    first, read by a script: each step's charges are the ones the result states
    for the same atoms.  THE SILENT FAILURE: a charge left in the engine's order,
    the carbon's on an oxygen -- measured 0.31 e off on a real 52-atom run."""
    from molbuilder.postprocess import read_spectra_data, read_steps
    run = real_co2_vibration.attempt("freq")
    result = read_spectra_data(next(run.glob("*.spectra.nc")))
    steps = read_steps(run / "fc")
    for name, rows in result["partial_charges"]["charges_e"].items():
        np.testing.assert_allclose(steps.charges_e[name][:len(rows)], rows)


@makes_a_real_run("module", "molbuilder-siesta")
def real_ordered_co2_vibration(tmp_path_factory):
    """The shared run's twin with the stage's ``raman-order`` putting mode 4
    ahead (2), mode 3 on (1), the bend mode 1 on (1) where *Raman for* leaves
    it off, and one line a person mistyped (`engines/vibration-raman.md`
    § 3) -- this module's alone
    (`process/testing.md`: a run one module reads is that module's)."""
    from support import real_runs
    return real_runs.vibration(tmp_path_factory, name="ordered-vibration",
                               order="# mode weight\n4 2\n3 1\n1 1\n"
                                     "twelve 5\n")


def test_the_optical_calls_run_in_the_weights_order_and_read_back_the_same(
        real_ordered_co2_vibration, real_co2_vibration):
    """`engines/vibration-raman.md` § 3: with the stage's
    ``raman-order`` putting mode 4 ahead, mode 3 and mode 1 on, the walk
    runs the equilibrium first, then mode 4's two calls, then mode 1's -- a
    mode *Raman for* leaves off, on by its line, equal weights by mode
    number -- then mode 3's, and mode 2,
    off, never: its calls *left out* -- the pick choosing each next, the
    walk following it; a line of the file mistyped is said in the walk's
    log; and the result reads back by mode and side as the run by *Raman
    for* alone does: the same strengths for the modes both computed.
    THE FAILURE IT CATCHES: weights the walk does not follow, a mode off
    that runs, or a result that reads the calls by the order they ran in."""
    from molbuilder.postprocess import raman_view
    from molbuilder.runfiles import ROLE_POINTS
    from molbuilder.runpoints import read_index
    run = real_ordered_co2_vibration.attempt("freq")
    index = read_index(next(run.glob(f"*{ROLE_POINTS}")))
    mode_of = {}
    for e in index.get("points") or []:
        f = e.get("facts") or {}
        if e.get("phase") == "optical":
            mode_of[f.get("name")] = f.get("mode")
    started = []
    # THE WALK'S LOG, in the stage's `launch/` (`engines/vibration-siesta-run.md` § 3).
    for log in sorted((run.parent / "launch").glob("*.log")):
        for line in log.read_text(errors="replace").splitlines():
            if "-> freq@optical@" in line and " starts" in line:
                started.append(line.split("freq@optical@")[1].split()[0])
    assert [mode_of.get(n, "?") for n in started] == [
        None, 4, 4, 1, 1, 3, 3], (started, mode_of)
    said = " ".join(log.read_text(errors="replace")
                    for log in (run.parent / "launch").glob("*.log"))
    assert ("raman-order: 'twelve 5' is not a mode from 1 and a weight "
            "from 0") in said, said[-2000:]
    ordered = raman_view(run, laser_nm=633.0)
    plain = raman_view(real_co2_vibration.attempt("freq"), laser_nm=633.0)
    got = {m.index_1based: m for m in ordered.modes}
    assert {k: m.state for k, m in got.items()} == {
        1: "finished", 2: "left out", 3: "finished", 4: "finished"}, got
    for m in plain.modes:
        if m.index_1based not in _ON_MODES:
            continue
        assert got[m.index_1based].state == "finished"
        assert got[m.index_1based].strength_laser_a4_amu == pytest.approx(
            m.strength_laser_a4_amu, rel=1e-6)



def test_a_vibration_holding_both_held_labels_gives_each_back_on_its_atoms(
        real_co2_held_twice):
    """`engines/vibration.md` § 2.3a (the user, 2026-12-09: "all the
    information is reserved throughout the process, we only need to make
    sure during sorting/recovery of atom index during calculation is always
    correct in handling the labels"): the road's CO2, its carbon
    `frozen_atoms` and its second oxygen `frozen_for_spectrum`, run as a
    SIESTA vibration -- both held first in its decks, its force constants
    taken over the first oxygen alone -- and its result, read as a person's
    script reads it (`postprocess.vibration`), states each label on the atom
    it was set on, in the user order.  THE SILENT FAILURES: a spectrum taken
    with the spectrum's atom free; a label landing on another atom after the
    run, the next calculation holding the wrong one."""
    from molbuilder.postprocess import vibration
    got = vibration(real_co2_held_twice.attempt("freq"))
    assert list(got.free_atom_idxs) == [0], got.free_atom_idxs
    s = got.structure
    assert s.elements == ["O", "O", "C"], s.elements
    assert (s.label(FROZEN_LABEL), s.label(FROZEN_FOR_SPECTRUM_LABEL)) == ([2], [1]), s.labels()
