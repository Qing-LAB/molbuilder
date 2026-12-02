"""A SCRIPT'S EXPORT IS THE COMMAND'S: `molbuilder.postprocess.export` and
`molbuilder jobset export` write a calculation's export by one door, and the
Results tab's Export sends the same composition (`model/datafiles.md` § 5a,
*Written into a folder*; the user, 2026-11-30: "Add the script export"); a
path inside a run exports that run, the calculation's folder or a stage's
the newest (the user, 2026-12-01: "The run the path names").

THE FAILURE IT CATCHES: a script's export composed or written apart from the
command's -- a second copy that drifts: a file left out, the Raman view taken
otherwise, what it holds without left unsaid, a folder inside the
calculation written into, an ask the table holds unreachable from a script,
a refusal that names an ask as the other door writes it, or a run named and
another run's result exported in its place.

THE INPUT: the runs molbuilder carries -- the SIESTA CO2 and the PySCF
methanol (`engines/vibration-frames.md` § 6.1; `process/testing.md` § 6, the
carried runs) -- copied into a projects tree of the test's own as the
example notebook copies it (`support.real_runs.carried`): their results,
their data files and the CO2's optical calls, no steps; no engine runs.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import zipfile

import pytest

#: The laser the Raman view is asked at, nm -- a helium-neon's.
LASER_NM = 633.0


@pytest.fixture
def co2(isolated_projects_root):
    """The carried CO2 copied into this test's tree, its calculation's
    folder."""
    from support.real_runs import carried
    return carried(isolated_projects_root, "CO2")


def _command(calc, to, asks):
    """`molbuilder jobset export` of ``calc`` into ``to`` as NetCDF, each ask
    of ``asks`` as its option -- a flag set by itself, a number with its
    value."""
    from support.road import jobset
    options = []
    for name, value in asks.items():
        options += (["--" + name.replace("_", "-")]
                    + ([] if value is True else [value]))
    return jobset("export", "--bundle", calc, "--format", "netcdf", "--to",
                  to, *options)


def _notes(output: str) -> list:
    """The note lines a command printed, as it printed them."""
    return [line for line in output.splitlines() if line.startswith("note: ")]


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_scripts_export_writes_the_files_the_command_writes(co2, tmp_path):
    """`model/datafiles.md` § 5a: the script's door writes, file for file,
    what `jobset export --laser-nm` writes of the same calculation -- the
    result's data file and its optical calls byte for byte as the run wrote
    them, and the Raman view at the laser as its reader reads it back (the
    view's file is composed twice, each time stamped anew) -- and says what
    it holds without as the command's notes say it, a sentence each (no
    steps file: the carried run holds no step, `engines/vibration-frames.md`
    § 6.1); named by a file inside the calculation, it is that calculation's
    export; and nothing is written into the calculation."""
    from molbuilder.postprocess import export, read_raman_data
    before = sorted(p for p in co2.rglob("*"))
    written = export(co2, tmp_path / "by-script", laser_nm=LASER_NM)
    said = _command(co2, tmp_path / "by-command", {"laser_nm": LASER_NM})
    assert said.exit_code == 0, said.output
    by_command = tmp_path / "by-command" / written.path.name
    assert [p.name for p in written.files] == [
        "CO2.spectra.nc", "CO2.optical.nc", "CO2.raman.nc"], written.files
    assert sorted(p.name for p in by_command.iterdir()) == sorted(
        p.name for p in written.files)
    for name in ("CO2.spectra.nc", "CO2.optical.nc"):
        assert (written.path / name).read_bytes() == \
            (by_command / name).read_bytes(), name
    view = read_raman_data(written.path / "CO2.raman.nc")
    assert json.dumps(view, sort_keys=True) == json.dumps(
        read_raman_data(by_command / "CO2.raman.nc"), sort_keys=True)
    assert view["laser_nm"] == LASER_NM
    assert isinstance(written.said, tuple) and len(written.said) == 1 \
        and written.said[0].startswith("no CO2.steps.nc"), written.said
    assert _notes(said.output) == [f"note: {s}" for s in written.said], (
        said.output)
    inside = export(co2 / "01_freq" / "run-0" / "CO2.spectra.json",
                    tmp_path / "named-by-its-result", laser_nm=LASER_NM)
    assert [p.name for p in inside.files] == [p.name for p in written.files]
    for name in ("CO2.spectra.nc", "CO2.optical.nc"):
        assert (inside.path / name).read_bytes() == \
            (written.path / name).read_bytes(), name
    assert sorted(p for p in co2.rglob("*")) == before


@pytest.mark.parametrize("named", ["01_freq", "01_freq/run-0",
                                   "01_freq/run-0/CO2.spectra.json"])
def test_any_folder_or_file_inside_the_carried_run_names_its_calculation(
        named, co2, tmp_path):
    """`model/datafiles.md` § 5a: ``calculation`` is the calculation's
    folder or any file or folder inside it, read as the calculation it lies
    in -- on the carried CO2 too, whose every folder says what it is
    (`execution/project-layout.md` § 1.4a), its stage's folder among them:
    each named place exports the files the calculation's folder does.  THE
    SILENT FAILURE: the example's own stage folder refused as no
    calculation, sending a person to describe one that is."""
    from molbuilder.calculation import NotACalculation
    from molbuilder.postprocess import export
    whole = export(co2, tmp_path / "whole")
    try:
        inside = export(co2 / named, tmp_path / "inside")
    except NotACalculation as refused:
        inside = refused
    assert not isinstance(inside, NotACalculation), (
        f"{named} is refused as no calculation: {inside}")
    assert [p.name for p in inside.files] == [p.name for p in whole.files]
    for name in ("CO2.spectra.nc", "CO2.optical.nc"):
        assert (inside.path / name).read_bytes() == \
            (whole.path / name).read_bytes(), name


def _one_byte_apart(result):
    """The carried CO2's result ``result`` (a copy) one byte apart from the
    run's: the symmetric stretch's frequency moved in its eleventh decimal,
    which its reader still reads -- so an export says, by the sha256 its
    Raman view cites, which of two results it is of."""
    text = result.read_text()
    at = text.index('"frequency_cm1": 1305.30715260') + len(
        '"frequency_cm1": 1305.30715260')
    result.write_text(text[:at] + "8" + text[at + 1:])


def _ran_again(stage):
    """The stage's run-0 again as run-1 -- the newest -- its result one
    byte apart (:func:`_one_byte_apart`)."""
    shutil.copytree(stage / "run-0", stage / "run-1")
    _one_byte_apart(stage / "run-1" / "CO2.spectra.json")
    assert _sha256(stage / "run-1" / "CO2.spectra.json") != _sha256(
        stage / "run-0" / "CO2.spectra.json")


#: WHICH RUN AN EXPORT IS OF, a row each: the door it is asked at -- a
#: script, the command, the Results tab -- the path named, from the
#: calculation's folder, and the run whose result it holds: a path inside a
#: run, that run; the calculation's folder or its stage's, the newest
#: (`model/datafiles.md` § 5a; `engines/vibration.md` § 5.11, part 10).
_WHICH_RUN = {
    "a run's result, by a script": (
        "script", "01_freq/run-0/CO2.spectra.json", "run-0"),
    "a run's folder, by a script": ("script", "01_freq/run-0", "run-0"),
    "a file of a run's force-constant call, by a script": (
        "script", "01_freq/run-0/fc/CO2_01_freq.fdf", "run-0"),
    "the newest run's folder, by a script": ("script", "01_freq/run-1",
                                             "run-1"),
    "the stage's folder, by a script": ("script", "01_freq", "run-1"),
    "the calculation's folder, by a script": ("script", ".", "run-1"),
    "the calculation's folder, by the command": ("command", ".", "run-1"),
    "a run's result, by the Results tab": (
        "route", "01_freq/run-0/CO2.spectra.json", "run-0"),
    "a file of a run's force-constant call, by the Results tab": (
        "route", "01_freq/run-0/fc/CO2_01_freq.fdf", "run-0"),
}


@pytest.mark.parametrize("row", list(_WHICH_RUN))
def test_a_path_inside_a_run_exports_that_run(row, co2, tmp_path,
                                              web_client):
    """`model/datafiles.md` § 5a, `engines/vibration.md` § 5.11, part 10 (the
    user, 2026-12-01: "The run the path names"): on a calculation whose
    stage ran twice, a path inside a run -- its result, its folder, a file
    of one of its calls -- exports that run, at a script and at the Results
    tab alike, as the tab exports the run it shows; the calculation's folder
    or its stage's exports the newest, as the command does.  Which run is
    read off the Raman view the export composes at a laser, which cites the
    result it was computed from by its sha256.  THE SILENT FAILURE: a
    script naming the run it means and handed the newest run's result."""
    from molbuilder.postprocess import export, read_raman_data
    door, named, run = _WHICH_RUN[row]
    _ran_again(co2 / "01_freq")
    if door == "script":
        view_file = export(co2 / named, tmp_path / "out",
                           laser_nm=LASER_NM).path / "CO2.raman.nc"
    elif door == "command":
        said = _command(co2, tmp_path / "out", {"laser_nm": LASER_NM})
        assert said.exit_code == 0, said.output
        view_file = tmp_path / "out" / "CO2.vibration-netcdf" / "CO2.raman.nc"
    else:
        got = web_client.get("/api/export", query_string={
            "path": str(co2 / named), "format": "netcdf",
            "laser_nm": LASER_NM})
        assert got.status_code == 200, got.get_json()
        view_file = tmp_path / "CO2.raman.nc"
        view_file.write_bytes(zipfile.ZipFile(io.BytesIO(got.data)).read(
            "CO2.vibration-netcdf/CO2.raman.nc"))
    cited = read_raman_data(view_file)["derived_from"][0]
    assert cited == {"name": "CO2.spectra.json", "sha256": _sha256(
        co2 / "01_freq" / run / "CO2.spectra.json")}, (
        f"{named} exported "
        + next((r for r in ("run-0", "run-1") if cited["sha256"] == _sha256(
            co2 / "01_freq" / r / "CO2.spectra.json")), "neither run")
        + f", not {run}")


@pytest.mark.parametrize("door", ["script", "route"])
def test_a_run_named_with_no_result_is_refused_never_another_exported(
        door, co2, tmp_path, web_client):
    """`engines/vibration.md` § 5.11, part 10: a run named that holds no
    result yet -- its stage's newest holding one -- is refused, naming the
    run, at a script and at the Results tab alike; nothing is written.  THE
    SILENT FAILURE: the run on screen, or named, exported as another run's
    result."""
    from molbuilder.postprocess import export
    _ran_again(co2 / "01_freq")
    run = co2 / "01_freq" / "run-0"
    (run / "CO2.spectra.json").rename(tmp_path / "moved-aside.json")
    if door == "script":
        with pytest.raises(ValueError) as refused:
            export(run, tmp_path / "out")
        said = str(refused.value)
        assert not (tmp_path / "out").exists()
    else:
        got = web_client.get("/api/export", query_string={
            "path": str(run), "format": "netcdf"})
        assert got.status_code == 400, (got.status_code, got.headers)
        said = got.get_json()["error"]
    assert "01_freq/run-0 holds no result yet" in said, said


def test_a_sweeps_run_is_exported_by_naming_it(co2, tmp_path):
    """`model/datafiles.md` § 5a, `engines/vibration.md` § 5.11, part 10: a
    displacement sweep -- a second stage added through Task setup's Save,
    each stage holding a result -- exports from a script the run a path
    names, that stage's result; named by its calculation's folder it is
    refused, nothing written, the refusal saying to name one stage's run.
    THE SILENT FAILURE: a sweep's run, open in the Results tab and
    exportable there, refused to the script that names it."""
    from molbuilder.postprocess import export, read_raman_data
    from support.road import ladder_edited
    assert ladder_edited({"added": [{"name": "freq_half", "overrides": {
        "fc_displacement": 0.02}}]}, co2)
    # THE SECOND STAGE'S RUN, its result the first's one byte apart.
    shutil.copytree(co2 / "01_freq", co2 / "02_freq_half")
    result = co2 / "02_freq_half" / "run-0" / "CO2.spectra.json"
    _one_byte_apart(result)
    try:
        written = export(result, tmp_path / "of-the-run", laser_nm=LASER_NM)
    except ValueError as refused:
        written = refused
    assert not isinstance(written, ValueError), (
        f"a sweep's run named by its result is refused: {written}")
    assert read_raman_data(written.path / "CO2.raman.nc")["derived_from"][
        0] == {"name": "CO2.spectra.json", "sha256": _sha256(result)}
    with pytest.raises(ValueError) as refused:
        export(co2, tmp_path / "of-the-calculation")
    said = str(refused.value)
    assert "sweeps the displacement over 2 stages" in said and (
        "name one stage's run" in said), said
    assert not (tmp_path / "of-the-calculation").exists()


def test_what_an_export_holds_without_is_a_sentence_each_named_by_its_door(
        co2, tmp_path):
    """`model/datafiles.md` § 5a, `engines/vibration.md` § 5.11, part 10:
    with no laser named, the export holds the data files and says the Raman
    view is not in it, and that it has no steps file -- two sentences, which
    the command prints a note line each; the laser each names as its door's
    caller writes it, ``laser_nm`` in a script, ``--laser-nm`` on the
    command line.  THE SILENT FAILURE: a script told to name an option it
    cannot pass."""
    from molbuilder.postprocess import export
    written = export(co2, tmp_path / "by-script")
    said = _command(co2, tmp_path / "by-command", {})
    assert said.exit_code == 0, said.output
    assert len(written.said) == 2, written.said
    view, steps = written.said
    assert "the Raman view is not in it" in view and "(laser_nm)" in view \
        and "--laser-nm" not in view, view
    assert steps == ("no CO2.steps.nc: it is made from the runs' own output "
                     "files, and none of CO2's runs has one with a step in "
                     "it"), steps
    notes = _notes(said.output)
    assert len(notes) == 2, said.output
    assert "the Raman view is not in it" in notes[0] \
        and "(--laser-nm)" in notes[0], notes
    assert notes[1] == f"note: {steps}", notes


#: A CARRIED RUN'S FOLDER ASKED FOR ITS STEPS, a row each: the carried
#: calculation, the folder, from the calculation's.  Each keeps its results
#: and none of its calls' output (`engines/vibration-frames.md` § 6.1).
_NO_STEPS = {
    "the carried CO2's force-constant call": ("CO2", "01_freq/run-0/fc"),
    "the carried methanol's run": ("methanol", "01_freq/run-0"),
}


@pytest.mark.parametrize("row", list(_NO_STEPS))
def test_a_carried_run_says_why_it_has_no_steps_to_read(
        row, isolated_projects_root):
    """`engines/optimization-postprocessing.md` § 3 (a run that has finished
    no step is refused by name), `engines/vibration-frames.md` § 6.1 (the
    carried runs keep their results, not their calls' own output): a
    carried run's folder, asked for its steps, is refused naming it and
    saying why -- it holds none of its run's output files, which a run's
    steps are read from -- as the export's note says of the steps file,
    whatever else the folder opens (the methanol's, its result).  THE
    SILENT FAILURE: a person told the steps are still to come, of a copy
    that will never hold them, or sent to read the result for them."""
    from molbuilder.postprocess import RunStepsError, read_steps
    from support.real_runs import carried
    name, folder = _NO_STEPS[row]
    asked = carried(isolated_projects_root, name) / folder
    with pytest.raises(RunStepsError) as refused:
        read_steps(asked)
    said = str(refused.value)
    assert said == (f"{asked} holds none of its run's output files -- a "
                    f"run's steps are read from its own output"), said


def test_the_results_tabs_export_says_its_sentences_in_the_pages_words(
        co2, tmp_path, web_client):
    """`model/datafiles.md` § 5a, `web/projects.md` § 5: the Results tab's
    Export -- the one route, `GET /api/export`, asked at the result the
    viewer shows -- says what the export holds without on the one line a
    response header is, ``X-Molbuilder-Said``: the export's sentences in
    order, ``; `` between them, each ask named as the page names it -- the
    laser by the words its box shows on the page as served
    (`/partials/spectra-inspector`), never by the request's key; and a
    key no export asks is refused, a 400, in the request's own terms: the
    key as sent, the ask it is close to, and the asks' names.  THE SILENT
    FAILURES: the page's line naming a key no person types, or losing a
    sentence; a misspelled ask taken and ignored, or refused in the boxes'
    words, which name no key to send and match none."""
    from molbuilder.postprocess import export
    from support.pages import label_of
    written = export(co2, tmp_path / "by-script")
    laser_box = label_of(web_client.get("/partials/spectra-inspector")
                         .get_data(as_text=True), "raman-laser")
    assert laser_box, "the page holds no labelled laser box"
    shown = str(co2 / "01_freq" / "run-0" / "CO2.spectra.json")
    got = web_client.get("/api/export", query_string={
        "path": shown, "format": "netcdf"})
    assert got.status_code == 200, got.get_json()
    view, steps = got.headers["X-Molbuilder-Said"].split("; ")
    assert view == written.said[0].replace("(laser_nm)",
                                           f"(the {laser_box} box)"), view
    assert steps == written.said[1], steps
    refused = web_client.get("/api/export", query_string={
        "path": shown, "format": "netcdf", "lazer_nm": LASER_NM})
    error = refused.get_json()["error"]
    assert refused.status_code == 400 and error.startswith(
        "unknown key 'lazer_nm' (did you mean 'laser_nm'?) -- known keys: "
        "laser_nm, "), error


#: A REFUSAL AT EACH DOOR, a row each: the carried calculation, the door,
#: where it is asked to write -- ``inside`` the calculation, ``there``: a
#: folder the export's name is in already, ``file``: a file of the person's
#: where the folder goes, ``out`` a folder of its own -- what it is asked,
#: and the words it refuses in, each ask named as that door's caller writes
#: it, and a box as the page as served labels it (``{share_box}``).
_REFUSED = {
    "a folder inside the calculation, by a script": (
        "CO2", "script", "inside", {},
        ["is inside the calculation", "name another folder with to"]),
    "a folder inside the calculation, by the command": (
        "CO2", "command", "inside", {},
        ["is inside the calculation", "name another folder with --to"]),
    "the export's name there already, by a script": (
        "CO2", "script", "there", {},
        ["is there already", "name another folder with to; nothing was "
         "written"]),
    "the export's name there already, by the command": (
        "CO2", "command", "there", {},
        ["is there already", "name another folder with --to; nothing was "
         "written"]),
    "a file where the folder goes, by a script": (
        "CO2", "script", "file", {},
        ["stopped", "-- nothing was written"]),
    "a file where the folder goes, by the command": (
        "CO2", "command", "file", {},
        ["is a file"]),
    "a width with no laser, by a script": (
        "CO2", "script", "out", {"broaden_ev": 0.1},
        ["broaden_ev is the Raman view's, taken at a laser -- name the "
         "laser (laser_nm) too"]),
    "a width with no laser, by the command": (
        "CO2", "command", "out", {"broaden_ev": 0.1},
        ["--broaden-ev is the Raman view's, taken at a laser -- name the "
         "laser (--laser-nm) too"]),
    "a share with no laser, by a script": (
        "CO2", "script", "out", {"activity_share": 0.01},
        ["activity_share is the Raman view's, taken at a laser -- name the "
         "laser (laser_nm) too"]),
    "a share with no laser, by the command": (
        "CO2", "command", "out", {"activity_share": 0.01},
        ["--activity-share is the Raman view's, taken at a laser -- name the "
         "laser (--laser-nm) too"]),
    "a share with no laser where no laser serves, by a script": (
        "methanol", "script", "out", {"activity_share": 0.01},
        ["activity_share is the Raman view's, taken at a laser, and this "
         "PySCF result's Raman is not SIESTA's optical route",
         "its marks at another share are the Results tab's ({share_box}) "
         "or a script's (engines/vibration-postprocessing.md § 3)"]),
    "a share with no laser where no laser serves, by the command": (
        "methanol", "command", "out", {"activity_share": 0.01},
        ["--activity-share is the Raman view's, taken at a laser, and this "
         "PySCF result's Raman is not SIESTA's optical route",
         "its marks at another share are the Results tab's ({share_box}) "
         "or a script's (engines/vibration-postprocessing.md § 3)"]),
    "a laser that is not one, by a script": (
        "CO2", "script", "out", {"laser_nm": -LASER_NM},
        ["laser_nm is the laser's wavelength in nm, a positive number"]),
    "a laser that is not one, by the command": (
        "CO2", "command", "out", {"laser_nm": -LASER_NM},
        ["--laser-nm is the laser's wavelength in nm, a positive number"]),
    "a share that is not one, by a script": (
        "CO2", "script", "out", {"laser_nm": LASER_NM, "activity_share": 2.0},
        ["activity_share is a share of the strongest real mode's strength, "
         "between 0 and 1"]),
    "a share that is not one, by the command": (
        "CO2", "command", "out", {"laser_nm": LASER_NM,
                                  "activity_share": 2.0},
        ["--activity-share is a share of the strongest real mode's strength, "
         "between 0 and 1"]),
    "a transport's ask, by a script": (
        "CO2", "script", "out", {"dos_per_orbital": True},
        ["dos_per_orbital is asked by the export of a transport calculation"]),
    "a transport's ask, by the command": (
        "CO2", "command", "out", {"dos_per_orbital": True},
        ["--dos-per-orbital is asked by the export of a transport "
         "calculation"]),
    "a name no export asks, by a script": (
        "CO2", "script", "out", {"lazer_nm": LASER_NM},
        ["unknown key 'lazer_nm' (did you mean 'laser_nm'?)"]),
}


@pytest.mark.parametrize("row", list(_REFUSED))
def test_an_export_is_refused_by_name_at_either_door(
        row, isolated_projects_root, tmp_path, web_client):
    """`model/datafiles.md` § 5a: the one road refuses, nothing written, a
    folder inside the calculation, a folder its name is in already, a file
    where the folder goes -- saying nothing was written -- a width or share
    with no laser and a laser that is not one (`engines/vibration.md`
    § 5.11, part 10: a share named of a result whose Raman no laser serves,
    the PySCF methanol's, sends the person to where its marks at another
    share are asked -- the Results tab's box, by the words the page as
    served labels it with), an ask of another kind's export, and -- a
    script's keyword -- a name no export asks; at the command and in a
    script alike, each in its words, the ask named as that door's caller
    writes it.  THE SILENT FAILURES: a script told of an option it cannot
    pass, a misspelled ask taken and ignored, the export written into the
    calculation's own records, a person told to remove a part export that
    was never written, or pointed at a box by words the page does not
    show."""
    from molbuilder.postprocess import export
    from support.pages import label_of
    from support.real_runs import carried
    name, door, where, asks, words = _REFUSED[row]
    calc = carried(isolated_projects_root, name)
    share_box = label_of(web_client.get("/partials/spectra-inspector")
                         .get_data(as_text=True), "activity-share")
    assert share_box, "the page holds no labelled share box"
    to = {"inside": calc / "exported", "there": tmp_path / "there",
          "file": tmp_path / "a-file", "out": tmp_path / "out"}[where]
    if where == "there":
        export(calc, to)
    if where == "file":
        to.write_text("a person's own file\n")
    before = sorted(p for p in tmp_path.rglob("*"))
    if door == "script":
        with pytest.raises(ValueError) as refused:
            export(calc, to, **asks)
        said = str(refused.value)
    else:
        r = _command(calc, to, asks)
        assert r.exit_code != 0 and isinstance(r.exception, SystemExit), (
            r.output, r.exception)
        said = r.output
    assert all(w.format(share_box=share_box) in said for w in words), said
    assert sorted(p for p in tmp_path.rglob("*")) == before
    assert where != "file" or to.read_text() == "a person's own file\n"
