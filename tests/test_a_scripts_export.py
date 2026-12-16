"""A SCRIPT'S EXPORT IS THE COMMAND'S: `molbuilder.postprocess.export` and
`molbuilder jobset export` write a calculation's export by one door, and the
Results tab's Export sends the same composition (`model/datafiles.md` § 5a,
*Written into a folder*; the user, 2026-11-30: "Add the script export"); a
path inside a run exports that run, the calculation's folder or a stage's
the newest (the user, 2026-12-01: "The run the path names"), and says which
run it read (the user, 2026-12-02: "it has to be explicit").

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
    # WHICH RUN IT READ, said first: the calculation's folder names its
    # stage's newest (the user, 2026-12-02: "it has to be explicit").
    assert isinstance(written.said, tuple) and len(written.said) == 2 \
        and written.said[0] == ("read CO2/01_freq/run-0, the newest run of "
                                "CO2's first stage") \
        and written.said[1].startswith("no CO2.steps.nc"), written.said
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
#: calculation's folder, the run whose result it holds -- a path inside a
#: run, that run; the calculation's folder or its stage's, the newest
#: (`model/datafiles.md` § 5a; `engines/vibration.md` § 5.11, part 10) --
#: and the sentence saying which run it read, first among what it says,
#: wherever the path named is not the run's own folder or its result
#: (`None`): the user, 2026-12-02, "it has to be explicit".
_WHICH_RUN = {
    "a run's result, by a script": (
        "script", "01_freq/run-0/CO2.spectra.json", "run-0", None),
    "a run's folder, by a script": ("script", "01_freq/run-0", "run-0",
                                    None),
    "a file of a run's force-constant call, by a script": (
        "script", "01_freq/run-0/fc/CO2_01_freq.fdf", "run-0",
        "read CO2/01_freq/run-0, the run CO2/01_freq/run-0/fc lies in"),
    "the newest run's folder, by a script": ("script", "01_freq/run-1",
                                             "run-1", None),
    "the stage's folder, by a script": (
        "script", "01_freq", "run-1",
        "read CO2/01_freq/run-1, the stage's newest run"),
    "the calculation's folder, by a script": (
        "script", ".", "run-1",
        "read CO2/01_freq/run-1, the newest run of CO2's first stage"),
    "the calculation's folder, by the command": (
        "command", ".", "run-1",
        "read CO2/01_freq/run-1, the newest run of CO2's first stage"),
    "a run's result, by the Results tab": (
        "route", "01_freq/run-0/CO2.spectra.json", "run-0", None),
    "a file of a run's force-constant call, by the Results tab": (
        "route", "01_freq/run-0/fc/CO2_01_freq.fdf", "run-0",
        "read CO2/01_freq/run-0, the run CO2/01_freq/run-0/fc lies in"),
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
    result it was computed from by its sha256; and where the path named is
    not the run's own folder or its result, the export says first which run
    it read -- in a script's ``said``, the command's first note, the page's
    line.  THE SILENT FAILURES: a script naming the run it means and handed
    the newest run's result; a folder read as a run nobody named, unsaid."""
    from molbuilder.postprocess import export, read_raman_data
    door, named, run, which = _WHICH_RUN[row]
    _ran_again(co2 / "01_freq")
    if door == "script":
        written = export(co2 / named, tmp_path / "out", laser_nm=LASER_NM)
        view_file = written.path / "CO2.raman.nc"
        said = list(written.said)
    elif door == "command":
        out = _command(co2, tmp_path / "out", {"laser_nm": LASER_NM})
        assert out.exit_code == 0, out.output
        view_file = tmp_path / "out" / "CO2.vibration-netcdf" / "CO2.raman.nc"
        said = [n[len("note: "):] for n in _notes(out.output)]
    else:
        got = web_client.get("/api/export", query_string={
            "path": str(co2 / named), "format": "netcdf",
            "laser_nm": LASER_NM})
        assert got.status_code == 200, got.get_json()
        view_file = tmp_path / "CO2.raman.nc"
        view_file.write_bytes(zipfile.ZipFile(io.BytesIO(got.data)).read(
            "CO2.vibration-netcdf/CO2.raman.nc"))
        said = json.loads(got.headers["X-Molbuilder-Said"])
    if which is None:
        assert not any(s.startswith("read ") for s in said), said
    else:
        assert said[0] == which, said
    cited = read_raman_data(view_file)["derived_from"][0]
    assert cited == {"name": "CO2.spectra.json", "sha256": _sha256(
        co2 / "01_freq" / run / "CO2.spectra.json")}, (
        f"{named} exported "
        + next((r for r in ("run-0", "run-1") if cited["sha256"] == _sha256(
            co2 / "01_freq" / r / "CO2.spectra.json")), "neither run")
        + f", not {run}")


#: A RUN READ THAT HOLDS NO RESULT, a row each: the door, the path named
#: from the calculation's folder, the run with no result, and how it came
#: to hold none -- the run named, its result moved aside, the stage having
#: run twice (:func:`_ran_again`), its newest holding one; or the newest
#: itself, read for the calculation's folder or its stage's: a second run
#: opened, its folder's own record alone -- the folder a launch whose send
#: was refused leaves (`continuation.REFUSED_OPEN`), made by copying that
#: one record, as `test_vibration_frames.py`'s run that holds no result is
#: made, the reason stated there.
_NO_RESULT = {
    "the run named, by a script": (
        "script", "01_freq/run-0", "run-0", "moved aside"),
    "the run named, by the Results tab": (
        "route", "01_freq/run-0", "run-0", "moved aside"),
    "the calculation's newest, by a script": (
        "script", ".", "run-1", "opened"),
    "the stage's newest, by the Results tab": (
        "route", "01_freq", "run-1", "opened"),
}


@pytest.mark.parametrize("row", list(_NO_RESULT))
def test_a_run_read_with_no_result_is_refused_never_another_exported(
        row, co2, tmp_path, web_client):
    """`engines/vibration.md` § 5.11, part 10: a run read that holds no
    result -- the run named, its stage's newest holding one; or the newest,
    a run a refused launch opened, read for the calculation's folder or its
    stage's -- is refused, naming the run and its state, at a script and at
    the Results tab alike; nothing is written.  THE SILENT FAILURES: the
    run on screen, or named, exported as another run's result -- the
    stage's older run read in the newest's place; a refusal naming no run,
    or saying its finish will write a result into a run that will never
    write one."""
    from molbuilder.postprocess import export
    door, named, empty, made = _NO_RESULT[row]
    stage = co2 / "01_freq"
    if made == "opened":
        (stage / "run-1").mkdir()
        shutil.copy(stage / "run-0" / "calcdir.json",
                    stage / "run-1" / "calcdir.json")
    else:
        _ran_again(stage)
        (stage / empty / "CO2.spectra.json").rename(
            tmp_path / "moved-aside.json")
    if door == "script":
        with pytest.raises(ValueError) as refused:
            export(co2 / named, tmp_path / "out")
        said = str(refused.value)
        assert not (tmp_path / "out").exists()
    else:
        got = web_client.get("/api/export", query_string={
            "path": str(co2 / named), "format": "netcdf"})
        assert got.status_code == 400, (got.status_code, got.headers)
        said = got.get_json()["error"]
    assert said.startswith(f"CO2/01_freq/{empty} holds no vibration result")\
        and "its state is " in said, said


#: A REFUSAL AFTER A FOLDER WAS READ AS A RUN, a row each: the door, the
#: path named from the calculation's folder, and the sentence saying which
#: run was read -- ``None`` where the run's own folder was named.  Each asks
#: the carried CO2's Raman view at a laser of -633 nm, which the view
#: refuses.
_READ_THEN_REFUSED = {
    "the calculation's folder, by a script": (
        "script", ".",
        "read CO2/01_freq/run-0, the newest run of CO2's first stage"),
    "the calculation's folder, by the command": (
        "command", ".",
        "read CO2/01_freq/run-0, the newest run of CO2's first stage"),
    "the stage's folder, by the Results tab": (
        "route", "01_freq", "read CO2/01_freq/run-0, the stage's newest run"),
    "the run's own folder, by a script": ("script", "01_freq/run-0", None),
}


@pytest.mark.parametrize("row", list(_READ_THEN_REFUSED))
def test_a_refusal_after_a_folder_was_read_as_a_run_names_that_run(
        row, co2, tmp_path, web_client):
    """`engines/vibration.md` § 5.11, part 10 (the user, 2026-12-02: a
    refusal after a folder's resolution names the run too): what the run
    read refuses -- its Raman view asked at a laser that is no positive
    number -- is said with which run was read first, at a script, the
    command and the Results tab alike; where the run's own folder was
    named, the refusal alone.  Nothing is written.  THE SILENT FAILURE: a
    refusal of the run read in place of the folder named, which names no
    run -- the person looks in another."""
    from molbuilder.postprocess import export
    door, named, which = _READ_THEN_REFUSED[row]
    if door == "script":
        with pytest.raises(ValueError) as refused:
            export(co2 / named, tmp_path / "out", laser_nm=-633.0)
        said = str(refused.value)
    elif door == "command":
        r = _command(co2, tmp_path / "out", {"laser_nm": -633.0})
        assert r.exit_code != 0 and isinstance(r.exception, SystemExit), (
            r.output, r.exception)
        said = r.output
    else:
        got = web_client.get("/api/export", query_string={
            "path": str(co2 / named), "format": "netcdf", "laser_nm": "-633"})
        assert got.status_code == 400, (got.status_code, got.headers)
        said = got.get_json()["error"]
    flat = " ".join(said.split())
    refusal = "the laser's wavelength in nm, a positive number -- not -633"
    assert refusal in flat, said
    if which is None:
        assert "read CO2/" not in flat, said
    else:
        assert f"{which}: " in flat and flat.index(which) < flat.index(
            refusal), said
    assert not (tmp_path / "out").exists()


def test_a_sweeps_run_is_exported_by_naming_it(co2, tmp_path, web_client):
    """`model/datafiles.md` § 5a, `engines/vibration.md` § 5.11, part 10: a
    displacement sweep -- a second stage added through Task setup's Save,
    each a run of its own -- exports from a script the run a path
    names, that stage's result.  Named by its calculation's folder -- by a
    script, by the command, whose ``--bundle`` is a calculation's folder
    alone, and by the Results tab at the calculation's root -- it is
    refused, nothing written, in the export's own words: the sweep's
    stages, each a run of its own -- said so before the second has run, when
    it holds no result yet -- and the two ways to the export of one
    result, the Results tab's Export of the run it shows or a script naming
    that run's folder (the user, 2026-12-02: the export command does not
    grow).  THE SILENT FAILURES: a refusal claiming results no run holds; a
    sweep's run, open in the Results tab and exportable there, refused to the
    script that names it; the command told to name a
    stage's folder, which its ``--bundle`` refuses -- a loop."""
    from molbuilder.postprocess import export, read_raman_data
    from support.road import ladder_edited
    assert ladder_edited({"added": [{"name": "freq_half", "overrides": {
        "fc_displacement": 0.02}}]}, co2)
    # BEFORE THE SECOND STAGE HAS RUN the folder is a sweep's already, and
    # the refusal says only what is true of it: no stage claimed a result.
    with pytest.raises(ValueError) as early:
        export(co2, tmp_path / "before-the-run")
    assert " ".join(str(early.value).split()).startswith(
        "CO2 sweeps the displacement over 2 stages, each a run of its own: "
        "an export is of one result"), str(early.value)
    # ... and the vibration door's own refusal, the same fact, its own way on.
    from molbuilder.postprocess import vibration
    with pytest.raises(ValueError) as by_vibration:
        vibration(co2)
    assert " ".join(str(by_vibration.value).split()) == (
        "CO2 sweeps the displacement over 2 stages, each a run of its own -- "
        "name one: a stage's folder (its newest run is read) or a run's"), \
        str(by_vibration.value)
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
    by_command = _command(co2, tmp_path / "of-the-command", {})
    assert by_command.exit_code != 0 and isinstance(
        by_command.exception, SystemExit), by_command.output
    by_route = web_client.get("/api/export", query_string={
        "path": str(co2), "format": "netcdf"})
    assert by_route.status_code == 400, by_route.status_code
    for said in (str(refused.value), by_command.output,
                 by_route.get_json()["error"]):
        flat = " ".join(said.split())
        assert ("CO2 sweeps the displacement over 2 stages, each a run of "
                "its own: an export is of one result -- open one run in "
                "the Results tab and use its Export, or name that run's "
                "folder in a script (postprocess.export)") in flat \
            and "a stage's folder" not in flat, said
    assert not (tmp_path / "of-the-calculation").exists()
    assert not (tmp_path / "of-the-command").exists()
    # A STAGE'S FOLDER READS THAT STAGE'S NEWEST RUN, and says so.
    staged = export(co2 / "02_freq_half", tmp_path / "of-the-stage",
                    laser_nm=LASER_NM)
    assert staged.said[0] == ("read CO2/02_freq_half/run-0, the stage's "
                              "newest run"), staged.said
    assert read_raman_data(staged.path / "CO2.raman.nc")["derived_from"][
        0] == {"name": "CO2.spectra.json", "sha256": _sha256(result)}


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
    assert len(written.said) == 3, written.said
    which, view, steps = written.said
    assert which == ("read CO2/01_freq/run-0, the newest run of CO2's first "
                     "stage"), which
    assert "the Raman view is not in it" in view and "(laser_nm)" in view \
        and "--laser-nm" not in view, view
    assert steps == ("no CO2.steps.nc: it is made from the runs' own output "
                     "files, and none of CO2's runs has one with a step in "
                     "it"), steps
    notes = _notes(said.output)
    assert len(notes) == 3, said.output
    assert notes[0] == f"note: {which}", notes
    assert "the Raman view is not in it" in notes[1] \
        and "(--laser-nm)" in notes[1], notes
    assert notes[2] == f"note: {steps}", notes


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
    viewer shows -- says what the export holds without in the notes every
    answer carries, ``X-Molbuilder-Said``, a JSON list (`execution/
    job-contracts.md` § 6.1b): the export's sentences in order, each ask
    named as the page names it -- the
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
    # THE RESULT SHOWN IS ITS RUN'S OWN: nothing read in its place to say.
    view, steps = json.loads(got.headers["X-Molbuilder-Said"])
    assert view == written.said[1].replace("(laser_nm)",
                                           f"(the {laser_box} box)"), view
    assert steps == written.said[2], steps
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
    "a share that is a truth value, by a script": (
        "CO2", "script", "out", {"laser_nm": LASER_NM,
                                 "activity_share": True},
        ["activity_share is a share of the strongest real mode's strength, "
         "between 0 and 1 -- a ten-thousandth by default -- not True"]),
    "a laser that is a truth value, by a script": (
        "CO2", "script", "out", {"laser_nm": True},
        ["laser_nm is the laser's wavelength in nm, a positive number"]),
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
