"""SIESTA's Raman step and its verdict, on a CO2 whose two stretches are
nearly the symmetric pair: the road's CO2 (`support.road.CO2`, the carbon
held) at `MeshCutoff` 500 Ry, with Raman for all four modes, launched
twice: under the force-constant displacement, and under half of each mode's
zero-point amplitude (`engines/vibration-raman.md` § 1, § 2 and § 6.1; the
user, 2026-11-22 and 2026-11-29).  What these two runs measured -- the
strengths, the pushes, the mixed share and the curve's term -- is the method's
(`science/vibrational-optical-response.md` § 3.2b, § 7); the tests hold
each run to the rules those numbers rest on.

WHAT THE PHYSICS SAYS OF IT.  The held carbon is the molecule's centre of
inversion: a mode is Raman-active only if it is symmetric under it -- the
symmetric stretch -- and the antisymmetric stretch and both bends are
forbidden, their polarizability the same at +dQ
and -dQ.  The bends' mirror-image calls leave rounding alone; the
stretches, not quite the symmetric pair, mix, so the antisymmetric one carries
a share eta of the other, eta = (z2 - z1)/(z1 + z2) of its
oxygens' z components, and its strength eta^2 of the band's -- the same at
any step.  An allowed mode's strength is the derivative's square, which the
step does not change but for the central difference's dQ^2 term.

THE VERDICT IS THE RULE'S ON THESE STRENGTHS (`engines/vibration.md` § 6.6;
the user, 2026-11-29: "Add a floor", after this run read the mixed stretch
Raman-active, then "Keep it: one simple rule"): the symmetric stretch the one
Raman-active mode, the centre of inversion's verdict,
under both steps; the widest gap, stated beside it, between the mixed
stretch and the bends' rounding.

Each run: a relaxation, the force constants -- thirteen single points -- and
nine optical calls, at 500 Ry on ``RANKS`` ranks; the module's cost,
`process/testing.md` § 6.1a.
"""
from __future__ import annotations

import numpy as np
import pytest

from support.real_runs import (RealRun, co2_vibration, makes_a_real_run,
                               on_the_road, prepped, stage_status, taken)
from support.road import set_by_the_person

#: The two runs' settings beside the road's CO2's: the mesh at which its
#: stretches are the symmetric pair, Raman for every mode, the optical sum
#: at Gamma alone (a molecule's box).
AT_500 = {"mesh_cutoff": 500.0, "compute_raman": True, "raman_modes": "all",
          "optical_mesh": [1, 1, 1]}
#: Ranks each run takes -- a 500 Ry mesh on one rank is the run's cost.
RANKS = 8
#: The laser the view is asked at, nm -- a helium-neon's.
LASER_NM = 633.0


def _co2_at_500(tmp_path_factory, name: str, step: dict) -> RealRun:
    with on_the_road(tmp_path_factory, name) as tree:
        run = RealRun(tree=tree, bundle=co2_vibration(
            tree, f"P/spectrum/{name}", ranks=RANKS))
        set_by_the_person(run.bundle, {**AT_500, **step})
        prepped(run, "prep freq", stages=("freq",))
        taken(run, "launch freq", "launch", "task", "--stage", "freq",
              "--mode", "direct", "--foreground", "--yes")
    status = stage_status(run.bundle, "freq")
    assert status.state == "finished", (status.state, status.detail)
    return run


@makes_a_real_run("module", "molbuilder-siesta")
def by_the_force_constant_step(tmp_path_factory):
    """The 500 Ry CO2 under the force-constant displacement, the person's
    choice."""
    return _co2_at_500(tmp_path_factory, "co2-500-fc",
                       {"raman_step": "force_constant_step"})


@makes_a_real_run("module", "molbuilder-siesta")
def by_half_the_zero_point_amplitude(tmp_path_factory):
    """The same calculation under half of each mode's zero-point amplitude,
    the default -- the carried CO2's run (`tools/make_example_runs.py`)."""
    return _co2_at_500(tmp_path_factory, "co2-500-zp", {})


def _viewed(run):
    """The run's result and its Raman view at the laser -- the one door the
    load door, the export and a script ask (`spectra.raman.raman_view_of`)."""
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from molbuilder.sidecars.spectra import parse_spectra_json
    from molbuilder.spectra.raman import raman_view_of
    path = on_label_at(run.attempt("freq"), ROLE_SPECTRA)
    return (parse_spectra_json(path),
            raman_view_of(path, laser_nm=LASER_NM, states={},
                          run_state=None).to_wire())


def _modes_by_motion(result):
    """``{"bend": [k, k'], "apart": k, "together": k}`` -- each mode by how
    the oxygens move: off the axis (a bend), or along it, in opposite
    directions (both bonds longer at once) or the same way."""
    out = {"bend": []}
    for m in result.modes:
        z = np.asarray(m.eigenvector_canonical)[:, 2]
        if np.abs(z).max() < 0.5 * np.abs(m.eigenvector_canonical).max():
            out["bend"].append(m.index_1based)
        else:
            out["apart" if z[0] * z[1] < 0 else "together"] = m.index_1based
    return out


def _verdicts(view):
    return {m["index_1based"]: m["raman_active"] for m in view["modes"]}


def _the_rule_said_where_it_cut(view):
    """The view's verdicts are its strengths against the cut it states, the
    cut a ten-thousandth of the strongest, and the widest gap stated beside
    it -- named a gap, between the mixed stretch and the strongest
    rounding: the rule's statement and its verdict one."""
    strength = {m["index_1based"]: m["strength_laser_a4_amu"]
                for m in view["modes"]}
    cut = view["cut"]
    assert _verdicts(view) == {k: s > cut["cut_a4_amu"]
                               for k, s in strength.items()}, (cut, strength)
    assert view["band"] == {"holds_a_band": True, "found": "gap"}, view
    assert cut["cut_a4_amu"] == pytest.approx(1e-4 * max(strength.values()))
    ordered = sorted(strength.values(), reverse=True)
    assert (cut["above_gap_a4_amu"], cut["below_gap_a4_amu"]) == \
        pytest.approx((ordered[1], ordered[2])), cut


def _mixed_share(result, by):
    """The antisymmetric stretch's share of the other:
    eta^2, eta = (z2 - z1)/(z1 + z2) of its oxygens' z components -- its
    mixing, eta."""
    z = np.asarray(next(m for m in result.modes
                        if m.index_1based == by["together"])
                   .eigenvector_canonical)[:, 2]
    return ((z[1] - z[0]) / (z[0] + z[1])) ** 2


def test_co2s_centre_of_inversion_leaves_one_raman_active_mode(
        by_the_force_constant_step):
    """THE VERDICT ON A REAL SIESTA CO2 (`engines/vibration-raman.md` § 2
    and § 6.1, `engines/vibration.md` § 6.6; `science/vibrational-optical-response.md`
    § 3.2b): the strengths at 633 nm along z of all four modes -- the
    symmetric stretch a band, both bends at rounding, the
    antisymmetric stretch its mixing's square of the band
    (within 10 %: the SCF's noise on a difference that small) -- judged by
    the rule, a ten-thousandth of the strongest: the one Raman-active mode
    the symmetric stretch, the cut stated.  Under the
    force-constant displacement every mode's frames push its most-moving
    atom the `.FC` header's step.

    THE SILENT FAILURES: a cut at the widest gap's middle, which read the
    mixed stretch Raman-active (the run that made the user add the floor); a
    verdict on the static strength; a cut stated that is not the one taken;
    a step stated that the frames were not pushed by; a forbidden mode's
    strength that is not its mixing -- a derivative taken from another
    mode's side."""
    result, view = _viewed(by_the_force_constant_step)
    by = _modes_by_motion(result)
    assert len(by["bend"]) == 2, by
    _the_rule_said_where_it_cut(view)
    verdict, strength = _verdicts(view), {
        m["index_1based"]: m["strength_laser_a4_amu"] for m in view["modes"]}
    assert verdict == {by["apart"]: True, by["together"]: False,
                       **{k: False for k in by["bend"]}}, view["modes"]
    assert strength[by["together"]] / strength[by["apart"]] == pytest.approx(
        _mixed_share(result, by), rel=0.1), strength
    assert view["cut"]["words"].startswith("Raman-active above "), view
    delta = result.engine_metadata["fc_displacement_ang"]
    assert view["step"] == {"rule": "force_constant_step",
                            "zero_point_fraction": None}, view["step"]
    assert result.raman_fd_step_ang == pytest.approx(delta)
    assert [m["largest_move_ang"] for m in view["modes"]] == pytest.approx(
        [delta] * 4, rel=1e-9)


def test_half_the_zero_point_amplitude_keeps_the_band_and_the_verdict(
        by_the_force_constant_step, by_half_the_zero_point_amplitude):
    """THE STEP TAKEN AS STATED (`engines/vibration-siesta-run.md` § 3
    and `engines/vibration-raman.md` § 6.1): under half of each mode's zero-point amplitude each mode's frames
    are the result's geometry moved by dQ = Q_zp / 2 at the mode's own
    frequency, the result states the rule and its fraction and no one step of a
    difference; the symmetric stretch reads the same
    strength as under the force-constant displacement within 1 % -- the
    central difference's dQ^2 term, below 1e-3 at both pushes -- the mixed
    stretch the same share of it, and every mode the same verdict.

    THE SILENT FAILURES: the frames pushed by one step and the derivative
    divided by another (the band off by the two steps' ratio squared, about
    4.5 on this stretch); the zero-point rule not applied, or applied to
    the force-constant step; a verdict moving with the step."""
    from molbuilder.oscillator import zero_point_amplitude_amu12_ang
    from molbuilder.runfiles import ROLE_OPTICAL
    from molbuilder.runs import on_label_at
    from molbuilder.spectra.optical_data import read_optical_data
    fc_result, fc_view = _viewed(by_the_force_constant_step)
    result, view = _viewed(by_half_the_zero_point_amplitude)
    assert view["step"] == {"rule": "zero_point_fraction",
                            "zero_point_fraction": 0.5}, view["step"]
    assert view["step_words"] == "half of each mode's zero-point amplitude"
    assert result.optical["step"] == view["step"]
    assert result.raman_fd_step_ang is None
    data = read_optical_data(on_label_at(
        by_half_the_zero_point_amplitude.attempt("freq"), ROLE_OPTICAL))
    assert data["settings"]["step"] == view["step"], data["settings"]
    modes = {m.index_1based: m for m in result.modes}
    reference, *sides = data["frames"]
    r0 = np.asarray(reference["position_ang"])
    for f in sides:
        m = modes[f["mode"]]
        dq = 0.5 * zero_point_amplitude_amu12_ang(m.frequency_cm1)
        assert f["dq_amu12_ang"] == pytest.approx(dq, rel=1e-9), f
        vec = np.zeros_like(r0)
        vec[result.free_atom_idxs] = np.asarray(m.eigenvector_canonical)
        assert np.allclose(np.asarray(f["position_ang"]) - r0,
                           f["side"] * dq * vec, atol=1e-5), f["mode"]
    _the_rule_said_where_it_cut(view)
    by, fc_by = _modes_by_motion(result), _modes_by_motion(fc_result)
    strength = {name: {m["index_1based"]: m["strength_laser_a4_amu"]
                       for m in v["modes"]} for name, v in
                (("fc", fc_view), ("zp", view))}
    assert strength["zp"][by["apart"]] == pytest.approx(
        strength["fc"][fc_by["apart"]], rel=1e-2), strength
    assert strength["zp"][by["together"]] / strength["zp"][by["apart"]] == \
        pytest.approx(_mixed_share(result, by), rel=0.1), strength
    named = {"bend": None, "apart": None, "together": None}
    assert ({k: _verdicts(view)[by[k]] for k in named if k != "bend"},
            [_verdicts(view)[k] for k in by["bend"]]) == (
        {k: _verdicts(fc_view)[fc_by[k]] for k in named if k != "bend"},
        [_verdicts(fc_view)[k] for k in fc_by["bend"]])


def test_the_page_shows_each_inactive_modes_number_and_its_verdict(
        by_the_force_constant_step, page, monkeypatch):
    """THE VERDICT ON THE PAGE (`web/spectra.md` § 3.3), the 500 Ry run's
    view at 633 nm asked as a person asks it: every mode's *Raman strength‡*
    cell its strength in the words the door serves beside it -- three
    significant figures, the cut's own wording -- the three modes the rule
    calls inactive (the mixed stretch, 1.6e-4, and both bends' rounding)
    with *inactive* after it, the band with its number alone; the table's
    CSV each strength, at the laser and static, unrounded, the verdict in
    ``raman_active_along_z_633nm_<width>eV_share_0.0001`` -- the share it
    was taken at, the default (`web/spectra.md` § 3) -- and each mode's push in
    ``raman_largest_move_ang``, the door's values as served.  THE SILENT
    FAILURES: an inactive mode's number rounded away to 0.00 -- in a cell
    or in the CSV -- the number a value is, hidden; a number written two
    ways; a verdict the page shows and the CSV leaves out."""
    import csv
    import io
    from conftest import point_the_one_door_at
    from molbuilder.postprocess import raman_view as door_view
    from molbuilder.runfiles import ROLE_SPECTRA
    from molbuilder.runs import on_label_at
    from support.live_server import serve
    from support.sidebar import result_picked, results_on
    run = by_the_force_constant_step
    point_the_one_door_at(run.tree.parent, monkeypatch.setenv)
    attempt = run.attempt("freq")
    result = on_label_at(attempt, ROLE_SPECTRA)
    served = door_view(result, laser_nm=LASER_NM).to_wire()
    by_mode = {m["index_1based"]: m for m in served["modes"]}
    with serve() as base:
        results_on(page, base, attempt)
        result_picked(page, result)
        page.wait_for_selector("#modes-tbody tr", state="attached",
                               timeout=30000)
        page.fill("#raman-laser", str(int(LASER_NM)))
        page.click("#view-update")
        page.wait_for_function(
            "() => document.getElementById('raman-col-head').textContent"
            "  === 'Raman strength‡ (Å⁴/amu)'", timeout=20000)
        rows = page.eval_on_selector_all(
            "#modes-tbody tr", "trs => trs.map(tr => [tr.dataset.mode, "
            "tr.querySelector('td.raman-col:not(.raman-static-col)')"
            ".textContent])")
        with page.expect_download() as caught:
            page.click("#modes-csv-btn")
        table = list(csv.DictReader(io.StringIO(
            open(caught.value.path(), encoding="utf-8").read())))
    cells = {int(k): v for k, v in rows}
    assert sorted(cells) == sorted(by_mode), cells
    inactive = sorted(k for k, m in by_mode.items()
                      if m["raman_active"] is False)
    assert len(inactive) == 3, by_mode
    for k, cell in cells.items():
        number, _, word = cell.partition(" ")
        assert word == ("inactive" if k in inactive else ""), cell
        assert number == by_mode[k]["strength_laser_a4_amu_words"], (
            cell, by_mode[k])
    words = f"along_z_633nm_{served['broaden_words']}eV"
    assert {int(r["index_1based"]): (
        float(r[f"raman_strength_a4_amu_{words}"]),
        float(r[f"raman_strength_static_a4_amu_along_z_"
                f"{served['broaden_words']}eV"]),
        r[f"raman_active_{words}_share_0.0001"],
        float(r["raman_largest_move_ang"]))
        for r in table} == {
        k: (m["strength_laser_a4_amu"], m["strength_static_a4_amu"],
            str(m["raman_active"]).lower(), m["largest_move_ang"])
        for k, m in by_mode.items()}, table
