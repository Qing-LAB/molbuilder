"""The doors a person's script reads a vibration result by
(`engines/vibration.md` § 6.8): each loads as its FIRST import, in a fresh
python, nothing of molbuilder loaded before it -- the script's one import,
`molbuilder.postprocess`, and molbuilder's own read of the result,
`molbuilder.sidecars.spectra.parse_spectra_json` -- and, on the carried runs
(`engines/vibration-frames.md` § 6.1), what `atom_index_map` cannot answer
it says in words true of the folder named.

THE SILENT FAILURES: an import cycle among molbuilder's own modules that
only shows when one of them is loaded first -- the CLI, the web app and the
test suite all load the parse package before it, so none of them meets it
-- and a person's script stopping at its first line, in words about a module
it never named (2.77.26's round 1: the result's module loading the parse
package, whose registered spectra parser imported the reader still
half-loaded); a refusal that names a cause the folder does not have.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

#: EACH DOOR, as a script's first line imports it (§ 6.8).
_FIRST_IMPORTS = {
    "the post-processing layer":
        "from molbuilder.postprocess import vibration, atom_index_map",
    "molbuilder's own read": (
        "from molbuilder.sidecars.spectra import parse_spectra_json"),
}


@pytest.mark.parametrize("door", list(_FIRST_IMPORTS))
def test_a_scripts_door_loads_as_its_first_import(tmp_path, door):
    """§ 6.8: the post-processing layer, a script's one import, and
    molbuilder's own read of the result each load in a python that has
    loaded nothing of molbuilder before."""
    proc = subprocess.run(
        [sys.executable, "-I", "-c",
         f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
         f"{_FIRST_IMPORTS[door]}; print('loaded')"],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env={"HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "c"),
             "XDG_STATE_HOME": str(tmp_path / "s"), "PATH": "/usr/bin:/bin"})
    assert proc.returncode == 0 and "loaded" in proc.stdout, \
        proc.stderr[-2000:]


#: WHAT `atom_index_map` SAYS OF A CARRIED RUN'S FOLDER it cannot map
#: (`model/parse.md` § 3, the `atom_index_map` row): the carried copy keeps
#: no deck, which states a run's atoms -- its result, which states its own,
#: named as the way on; a SIESTA run of points' root is no run of its own
#: -- each point is, by its own deck.
_UNMAPPED = {
    "a run kept without its deck": (
        "methanol", "01_freq/run-0", None,
        "the run keeps no deck, which states its atoms' count and order -- "
        "so its atoms' indices cannot be stated -- its result states them: "
        "name methanol.spectra.json"),
    "a run of points' root": (
        "CO2", "01_freq/run-0", None,
        "run-0 is a run of points: each point lists its atoms by its own "
        "deck -- name one of its points: relax, fc"),
    "the stage above a run of points": (
        "CO2", "01_freq", None,
        "01_freq is no run's folder: each run lists its atoms by its own "
        "deck -- name one of its runs: run-0/relax, run-0/fc"),
}


@pytest.mark.parametrize("case", list(_UNMAPPED))
def test_the_atom_index_map_of_a_carried_run_says_why_it_has_none(
        isolated_projects_root, case):
    """`model/parse.md` § 3's `atom_index_map` on the carried runs: what it
    cannot answer, refused by name (`AtomIndexUnknown`) in words true of
    the folder -- a run that keeps no deck says so (never a deck "written
    before 2.32.0" it does not have), naming its result, which states its
    atoms' indices, as the way on (never a dead end); a run of points' root
    names its points (never "no run's folder")."""
    from molbuilder.postprocess import AtomIndexUnknown, atom_index_map
    from support.real_runs import carried
    name, below, cls, words = _UNMAPPED[case]
    with pytest.raises(cls or AtomIndexUnknown) as refused:
        atom_index_map(carried(isolated_projects_root, name) / below)
    assert str(refused.value) == words


def test_an_export_of_a_path_in_no_calculation_is_refused_in_one_doors_words(
        isolated_projects_root, tmp_path):
    """`model/parse.md` § 3's `export`, and `molbuilder jobset export`: a
    path in no calculation has no export -- refused by name, nothing
    written, in the one door's words (`calculation.at` and `open`, through
    `calculation.refusal`), which the page's route prints too: a result
    file copied out of its calculation, the way on its own reader, never
    told to describe a calculation it cannot be; a folder holding no
    calculation, the way on a calculation's folder or describing one there,
    never only "describe first" (`jobset export --bundle` of a topic's
    folder).  THE SILENT FAILURES: a person sent to `molbuilder describe` in
    a folder holding one copied file; a script and the command saying two
    different things of one path."""
    import shutil
    from click.testing import CliRunner
    from molbuilder.calculation import NotACalculation
    from molbuilder.cli import cli
    from molbuilder.identity import as_typed
    from molbuilder.postprocess import export
    from support.real_runs import carried
    run = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0"
    loose = isolated_projects_root / "P" / "copied"
    loose.mkdir(parents=True)
    shutil.copy(run / "CO2.spectra.json", loose / "CO2.spectra.json")
    with pytest.raises(NotACalculation) as refused:
        export(loose / "CO2.spectra.json", tmp_path / "out")
    assert str(refused.value) == (
        f"{loose / 'CO2.spectra.json'} lies in no calculation -- no "
        f"task.json beside it or above it: a file copied out of a "
        f"calculation is read alone, by its own reader; name a "
        f"calculation's folder, or a file in one.")
    folder_words = (
        f"{loose.resolve()} is not a described calculation, and lies in none "
        f"-- no task.json at it or above it: name a calculation's folder, or "
        f"describe one there (`{as_typed('describe')}`).")
    with pytest.raises(NotACalculation) as refused:
        export(loose.resolve(), tmp_path / "out")
    assert str(refused.value) == folder_words
    r = CliRunner().invoke(cli, ["jobset", "export", "--bundle", "P/copied",
                                 "--format", "netcdf", "--to",
                                 str(tmp_path / "out")])
    assert isinstance(r.exception, SystemExit) and r.exit_code == 1, r.output
    assert " ".join(f"Error: {folder_words}".split()) in " ".join(
        r.output.split()), r.output
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("typed", ["relative", "absolute"])
def test_a_folder_below_a_run_of_points_names_its_points_in_the_runs_order(
        isolated_projects_root, monkeypatch, typed):
    """`model/parse.md` § 3's `atom_index_map` on a folder below a run of
    points' root -- a vibration's `optical/`, its calls planned in the order
    the run's index keeps (`runs-of-points.md` § 1.1, § 2.3: the optical
    calls "in the order the stage's raman-order weights set") -- refused by
    name, its points in that order, the folder named as a person types it:
    relative to where they stand, or in full.

    THE SILENT FAILURE: a refusal that became a bare `ValueError` for a path
    typed relative, or that named the calls by folder name."""
    import json
    from molbuilder.postprocess import AtomIndexUnknown, atom_index_map
    from support.real_runs import carried
    run = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0"
    index = run / "CO2_01_freq.points.json"
    kept = json.loads(index.read_text())
    calls = {e["rel"]: e for e in kept["points"]}
    kept["points"] = [e for e in kept["points"]
                      if e["rel"] not in ("optical/f000", "optical/f003")]
    kept["points"] += [calls["optical/f003"], calls["optical/f000"]]
    index.write_text(json.dumps(kept))

    def stated(folder, role, of):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "calcdir.json").write_text(json.dumps(
            {"schema": "molbuilder/calcdir@1", "role": role, "of": of}))
    stated(run / "optical", "container", "../../..")
    for call in ("f000", "f003"):
        stated(run / "optical" / call, "run", "../../../..")
    monkeypatch.chdir(isolated_projects_root)
    folder = (run / "optical" if typed == "absolute"
              else Path("P/spectrum/CO2/01_freq/run-0/optical"))

    with pytest.raises(AtomIndexUnknown) as refused:
        atom_index_map(folder)

    assert str(refused.value).endswith("name one of its runs: f003, f000"), \
        str(refused.value)
