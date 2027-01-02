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
        "deck -- name one of its points: relax, fc, optical/f000, "
        "optical/f001, optical/f002, optical/f003, optical/f004, "
        "optical/f005 and 3 more"),
    "the stage above a run of points": (
        "CO2", "01_freq", None,
        "01_freq is no run's folder: each run lists its atoms by its own "
        "deck -- name one of its runs: run-0/relax, run-0/fc, "
        "run-0/optical/f000, run-0/optical/f001, run-0/optical/f002, "
        "run-0/optical/f003, run-0/optical/f004, run-0/optical/f005 and 3 "
        "more"),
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
    monkeypatch.chdir(isolated_projects_root)
    folder = (run / "optical" if typed == "absolute"
              else Path("P/spectrum/CO2/01_freq/run-0/optical"))

    with pytest.raises(AtomIndexUnknown) as refused:
        atom_index_map(folder)

    # THE NAMES SHOWN, in the run's order as its index keeps it, the first
    # of its calls, then how many more: every call counted, whatever number
    # is shown.
    order = [Path(e["rel"]).name for e in kept["points"]
             if Path(e["rel"]).parent.name == "optical"]
    said = str(refused.value)
    head = ("optical is no run's folder: each run lists its atoms by its own "
            "deck -- name one of its runs: ")
    assert said.startswith(head), said
    names, _, more = said[len(head):].partition(" and ")
    shown = names.split(", ")
    assert shown == order[:len(shown)], (said, order)
    assert len(shown) + (int(more.removesuffix(" more")) if more else 0) \
        == len(order), (said, order)


def test_a_result_named_by_a_relative_path_reads_the_view_named_in_full(
        isolated_projects_root, monkeypatch):
    """`engines/vibration-frames.md` § 1's one rule the views' doors ask
    (`vibration_frames.result_file_of`): the result file a person's script
    names, with the reading of the run of points it belongs to -- named as
    a person types it, relative to where they stand, the Raman view of the
    carried CO2 the one named in full.

    THE SILENT FAILURE: a result file named relative whose run's reading
    crashed the view (`RunRef.at` on a relative folder), where 2.119.0
    returned it."""
    from molbuilder.postprocess import raman_view
    from support.real_runs import carried
    run = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0"
    monkeypatch.chdir(isolated_projects_root)
    full = raman_view(run / "CO2.spectra.json", laser_nm=633.0).to_wire()

    typed = raman_view(Path("P/spectrum/CO2/01_freq/run-0/CO2.spectra.json"),
                       laser_nm=633.0).to_wire()

    assert typed == full


#: WHERE A RESULT FILE IN NO RUN LIES, below the projects tree: outside
#: any run, and in a call's folder below a run's root, where 2.119.1's
#: `finish` wrote one (`engines/vibration-frames.md` § 1, *any other is a
#: result file in no run*).
_IN_NO_RUN = {"outside-any-run": "P/copies",
              "in-a-calls-folder": "P/spectrum/CO2/01_freq/run-0/fc"}


@pytest.mark.parametrize("lies", sorted(_IN_NO_RUN))
def test_a_result_file_in_no_run_is_refused_and_read_as_a_record(
        isolated_projects_root, web_client, lies):
    """`engines/vibration-frames.md` § 1 and `model/parse.md` § 3's two
    kinds of door *(the person, 2026-12-31: "reading a .json outside a
    result dir without any sign of additional information is simply not
    the right way to do it")*: the carried CO2's result copied outside any
    run, or into a call's folder below its run's root, named to a run's
    doors -- `vibration`, `raman_view`, and the Spectra page's load
    (`web/web-api.md` § 5a) -- is refused by name, in one sentence naming
    its run's folder and the record readers; the record reader reads the
    copy as the record it is.

    THE SILENT FAILURE: a copy read as a run's result with nothing of its
    run -- each Raman side said *finished* where no run answers it, the
    page served it with no run (2.119.0); a result in a call's folder read
    as its run's, beside the one its run's root holds (2.119.1)."""
    import json
    import shutil
    from molbuilder.postprocess import parse, raman_view, vibration
    from molbuilder.sidecars.spectra import SpectraJsonError
    from support.real_runs import carried
    run = carried(isolated_projects_root, "CO2") / "01_freq" / "run-0"
    copy = isolated_projects_root / _IN_NO_RUN[lies] / "CO2.spectra.json"
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(run / "CO2.spectra.json", copy)
    words = (f"{copy}: a result file in no run -- a vibration result is "
             f"read in its run: name its run's folder (…/01_freq/run-0) or "
             f"the result file there; or read this file as a record, as it "
             f"is -- postprocess.read_spectra_data for a .spectra.nc, "
             f"postprocess.parse for a .spectra.json")

    with pytest.raises(SpectraJsonError) as refused:
        vibration(copy)
    assert str(refused.value) == words
    with pytest.raises(SpectraJsonError) as refused:
        raman_view(copy, laser_nm=633.0)
    assert str(refused.value) == words
    r = web_client.post("/api/spectra/load", json={"path": str(copy)})
    assert (r.status_code, r.get_json().get("kind"),
            r.get_json()["error"]) == (400, "parse_error", words)

    assert parse(copy).payload == json.loads(copy.read_text())
