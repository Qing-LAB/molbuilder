"""THE BOND CHECK ON A REAL MOLECULE -- the carried methanol run's frames read
against its bonds, through every door that makes or shows a mode's frames
(`engines/vibration-frames.md` § 4.1; `engines/vibration.md` § 5.10 ①;
science `vibrational-averaging.md` § 2b.6).

WHY THE CARRIED RUN: it is the one real vibration molbuilder ships -- a
staggered PySCF methanol made down the road by `tools/make_example_runs.py`
(`engines/vibration-frames.md` § 6.1) -- and its methyl torsion is the
user's case: the plan for 2.88.0's example notebook put one photon on it,
and its three frames stretched O-H from 0.97 to 1.11 Å while every check
held (the shipped notebook put the photon on the C-O stretch).  Copied into a projects
tree of the test's own, as the example notebook copies it, and read through
the doors a person uses: the script's (`postprocess.vibration`), the
command line's (`molbuilder frameset from-mode`), the load door's
(`POST /api/spectra/load`).  No engine runs.

THE EXPECTATIONS are the contract's measured numbers (science § 2b.6's
table, the probe-plan reader's): at 300 K, three frames, the torsion's
outer frame lengthens O-H by 0.093 Å, all of it straight-line stretch, against
the bond's zero-point width 0.068 Å -- the sentence said; the C-O stretch
changes C-O by +-0.072 Å all first order, its straight-line stretch nothing
-- no sentence.
"""
from __future__ import annotations

import math
import shutil

import pytest

from molbuilder.postprocess import states

#: THE CONTRACT'S METHANOL (science § 2b.6), each mode at 300 K, three
#: frames: its mode, the bond it is read by, the outer frame's first-order
#: part and straight-line stretch on it, the bond's zero-point width, and
#: whether the sentence is said.  Atom indices: C 0, O 1, the hydroxyl H 5.
_METHANOL = {
    "the torsion": dict(mode=1, bond=(1, 5), first=0.0, stretch=0.093,
                        width=0.068, said=True),
    "the C–O stretch": dict(mode=3, bond=(0, 1), first=0.072, stretch=0.0,
                            width=None, said=False),
}

#: How near a number the contract states to three figures is met.
_NEAR = 0.0006


@pytest.fixture
def methanol(isolated_projects_root):
    """The carried run copied into this test's tree as
    ``P/spectrum/methanol``, as the example notebook copies it; its
    vibration run's folder, and ``P/structure`` for the sets written."""
    from molbuilder import data_dir
    carried = data_dir() / "examples" / "vibration-frames-run" / "methanol"
    calc = isolated_projects_root / "P" / "spectrum" / "methanol"
    shutil.copytree(carried, calc)
    (isolated_projects_root / "P" / "structure").mkdir(parents=True)
    return calc / "01_freq" / "run-0"


@pytest.mark.parametrize("case", list(_METHANOL))
def test_the_carried_methanols_frames_read_against_its_bonds(case, methanol):
    """`engines/vibration-frames.md` § 4.1 through `postprocess.vibration`:
    the bonds the vibration's bond rule finds -- C-O among them, which a
    nearest-neighbour reading misses -- and at the mode's outer frame each
    bond's change split, its straight-line stretch read against the bond's
    own zero-point
    width, the sentence said for the torsion and not for the stretch.  THE
    SILENT FAILURE: 2.88.0's -- the torsion's frames leaving the harmonic
    picture with every check holding."""
    from molbuilder.postprocess import vibration
    row = _METHANOL[case]
    v = vibration(methanol)
    assert v.bonds == ((0, 1), (0, 2), (0, 3), (0, 4), (1, 5))
    f = v.mode(row["mode"]).bind(states.thermal(temperature_k=300.0)).frames(3)
    bs = f.bond_stretches
    i = bs.atoms.index(row["bond"])
    assert abs(bs.first_order_ang[1, i]) == pytest.approx(row["first"],
                                                         abs=_NEAR)
    assert bs.straight_line_stretch_ang[1, i] == pytest.approx(
        row["stretch"], abs=_NEAR)
    if row["width"] is not None:
        assert bs.zero_point_width_ang[i] == pytest.approx(row["width"],
                                                           abs=_NEAR)
    assert bs.beyond is row["said"]
    assert len(bs.said) == (1 if row["said"] else 0), bs.said
    if row["said"]:
        assert bs.said[0].startswith(
            "the straight-line move of mode 1 stretches O–H (atom indices "
            "1 (O), 5 (H)) by 0.09"), bs.said
        assert bs.said[0] == f.said[-1]


@pytest.mark.parametrize("case", list(_METHANOL))
def test_frameset_from_mode_prints_the_bond_check(case, methanol):
    """`engines/vibration-frames.md` § 6: `molbuilder frameset from-mode`
    prints the bond check's numbers -- the largest straight-line stretch
    against its bond's zero-point width -- and, where it exceeds the width,
    the sentence as a note; the set written as asked.  THE SILENT FAILURE:
    a person writing the torsion's set from the command line told nothing
    of the bond its frames stretch."""
    from click.testing import CliRunner
    from molbuilder.cli import cli
    row = _METHANOL[case]
    k = row["mode"]
    r = CliRunner().invoke(cli, [
        "frameset", "from-mode", "P/spectrum/methanol/01_freq/run-0",
        "--mode", str(k), "--temperature", "300",
        "--out", f"P/structure/methanol-mode{k}.xyz"])
    assert r.exit_code == 0, r.output
    lines = r.output.splitlines()
    numbers = [s for s in lines
               if s.startswith(f"  the straight-line move of mode {k} ")]
    assert len(numbers) == 1, r.output
    notes = [s for s in lines if s.startswith("note: the straight-line move")]
    if row["said"]:
        assert "O–H (atom indices 1 (O), 5 (H)) by 0.09" in numbers[0]
        assert len(notes) == 1 and notes[0].endswith(
            "leave the harmonic picture there"), r.output
    else:
        assert notes == [], r.output


@pytest.mark.parametrize("case", list(_METHANOL))
def test_the_load_door_serves_each_bond_and_the_readouts_check(
        case, methanol, web_client, monkeypatch):
    """`engines/vibration.md` § 5.10 ①, `web-api.md`'s load door: the bonds
    (`results.bonds`, each with its length and zero-point width) and per
    mode each bond's change per unit Q and its r.m.s. stretch at the
    thermal spread -- at the record's 300 K, said -- served, never stored;
    and the frame-set readout's bond line for each frame count, the
    sentence for the torsion and not for the stretch.  The stretch's
    r.m.s. stretch of C-O is its outer frame's first-order part over
    sqrt(3), the frame at ``sqrt(3) sigma``.  THE SILENT FAILURE: the
    *Write frame set…* dialog silent about the torsion's straight-line
    stretch."""
    from support.pages import spectra_served
    row = _METHANOL[case]
    served = spectra_served(web_client, monkeypatch,
                            methanol / "methanol.spectra.json")
    assert served["bond_stretches_temperature_k"] == 300.0
    bonds = [tuple(b["atoms"]) for b in served["bonds"]]
    assert bonds == [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5)]
    i = bonds.index(row["bond"])
    if row["width"] is not None:
        assert served["bonds"][i]["zero_point_width_ang"] == pytest.approx(
            row["width"], abs=_NEAR)
    mode = next(m for m in served["modes"]
                if m["index_1based"] == row["mode"])
    stretch = mode["bond_stretches"][i]
    assert stretch["atoms"] == list(row["bond"])
    assert stretch["rms_stretch_ang"] == pytest.approx(
        row["first"] / math.sqrt(3.0), abs=_NEAR)
    line = mode["frameset"]["straight_line_stretch"]["3"]
    assert line.startswith(f"the straight-line move of mode {row['mode']} ")
    assert ("leave the harmonic picture there" in line) is row["said"], line


def _spread_over_zero_point(nu_cm1: float, temperature_k: float) -> float:
    """``sigma(T) / Q_zp = sqrt(2 n + 1)``, Bose and Einstein's ``n`` from
    CODATA (science § 2a)."""
    from scipy import constants as codata
    x = codata.h * codata.c * nu_cm1 * 100.0 / (codata.k * temperature_k)
    return math.sqrt(2.0 / math.expm1(x) + 1.0)


def test_the_load_door_serves_the_rms_stretch_at_the_temperature_asked(
        methanol, web_client, monkeypatch):
    """`engines/vibration.md` § 5.10 ①, `web-api.md`'s load door: asked
    ``temperature_k``, the r.m.s. stretches are at it, the temperature said
    back -- the C-O stretch's C-O at 1000 K its 300 K value, the outer
    frame's first-order part over sqrt(3), scaled by sigma(1000 K) /
    sigma(300 K), CODATA's.  THE SILENT FAILURE: the tab's temperature
    changed and the bonds' stretches still the record's."""
    from support.pages import spectra_served
    served = spectra_served(web_client, monkeypatch,
                            methanol / "methanol.spectra.json",
                            temperature_k=1000.0)
    assert served["bond_stretches_temperature_k"] == 1000.0
    mode = next(m for m in served["modes"] if m["index_1based"] == 3)
    nu = mode["frequency_cm1"]
    want = (_METHANOL["the C–O stretch"]["first"] / math.sqrt(3.0)
            * _spread_over_zero_point(nu, 1000.0)
            / _spread_over_zero_point(nu, 300.0))
    assert mode["bond_stretches"][0]["atoms"] == [0, 1]
    assert mode["bond_stretches"][0]["rms_stretch_ang"] == pytest.approx(
        want, abs=_NEAR)
