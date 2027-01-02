"""A FILE A READER CANNOT READ IS REFUSED BY NAME, IN ONE KIND --
`execution/job-contracts.md` § 6.1, from *"A file that is not what it says
is refused by name, in one kind"*, and § 6.1b (*every access judged key by
key, never by a version number*).

What reading refuses is a file that is not what it says -- not JSON, not
one object, a file of another schema or naming none, one that contradicts
itself -- in words: what it found, what this molbuilder reads; the refusal
carries one mark, `persist.FileRefused`, and the command line and the web
server say it at their edge.  A file of another version is no such file: a
door that reads it reads it, its version said beside what was read; a door
that acts -- describe, prep, launch -- refuses one a later molbuilder wrote,
and what it needs and an older file does not hold, naming the way on.  Each
rule here is a table of rows, each row a file as a person meets it on the
road: the calculation `molbuilder describe` writes, prepared by `jobset
prep`, its file then given another version or a content its reader does not
read.  Every version a row states is one a molbuilder wrote -- an older one
a release before this one wrote, or the next major, a later molbuilder's.

THE SILENT FAILURES: a Python traceback, or a server error, where a person
was owed the refusal's words; a calculation whose files mean what they meant
refused whole for the number one of them states (2.87.0 to 2.107.0); a
later molbuilder's file acted on, or told to be made again by an older
one's way; words naming the wrong thing -- a record that does not read said
as absent, a file named twice; a page that opens a calculation refusing it
whole for one file a gentler door says.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from support.road import (declare_bench, described, job_lines, jobset,
                          left_in_the_background, molbuilder, prep_groups,
                          prepared_here, read_as, road_tree, said_of, served,
                          typed_here)


def _set_schema(path: Path, schema: str) -> None:
    """``path``'s schema set to ``schema``, the rest as its writer wrote it
    -- a JSON record's ``schema`` key, a TOML file's ``schema`` line."""
    if path.suffix == ".json":
        path.write_text(json.dumps({**json.loads(path.read_text()),
                                    "schema": schema}, indent=2))
        return
    text, n = re.subn(r'(?m)^schema\s*=\s*"[^"]*"', f'schema = "{schema}"',
                      path.read_text())
    assert n == 1, path
    path.write_text(text)


def _set_sidecar_version(pair: Path, version: int) -> Path:
    """The structure pair ``pair``'s sidecar made to state ``version``, the
    rest as its writer wrote it; returns the sidecar."""
    from molbuilder.sidecars.molstruct import sidecar_path_for
    side = sidecar_path_for(pair)
    assert side.is_file(), side
    side.write_text(json.dumps({**json.loads(side.read_text()),
                                "schema_version": version}, indent=2))
    return side


def _said(r) -> str:
    """What a command said, its lines joined as one sentence."""
    return " ".join(r.output.split())


def _transport(tmp_path, monkeypatch) -> Path:
    """A transport calculation on the road, its first group prepared: a
    frame-less junction cited as a pair (`support.junction.bridged_chain`)
    stating the optimization it came from -- its junction composed and its
    composition recorded beside `task.json`."""
    from support.junction import bridged_chain
    junction = {**bridged_chain(), "info": {"calculation": {"contract": {}}}}
    tree = road_tree(tmp_path, monkeypatch, structure=junction)
    calc = described(tree, calculation="transport", name="T")
    prep_groups(calc, 1)
    return calc


#: THE WORDS OF A FILE A LATER MOLBUILDER WROTE, refused to an acting verb
#: (§ 6.1b) -- its way on the molbuilder that wrote it -- and said to a
#: reader, read for the keys this molbuilder knows.
_LATER = ("written by a later molbuilder than this one",
          "open it with the molbuilder that wrote it")
_LATER_READ = ("written by a later molbuilder",
               "the keys this molbuilder does not know are not read")

#: THE WAYS ON A FAMILY'S OLDER FILE WAS ONCE TOLD -- none of which a file a
#: later molbuilder wrote, or of another schema, is told.
_OLDER_WAYS = ("describe the calculation again", "writes it again",
               "probe --write", "jobset migrate", "prep anew",
               "give it back", "move it aside", "run the vibration again",
               "export the view again")


# --------------------------------------------------------------------- #
#  The command line's edge                                               #
# --------------------------------------------------------------------- #

#: A VERB THAT READS A FILE ON ITS WAY, a row each: what is typed, the
#: schema the calculation's benchmark plan is then given -- a later
#: molbuilder's, which `launch` acts on, or another schema's, which no door
#: reads -- and the words it is refused in.
_BENCH_VERBS = {
    "launch bench, no stage named, a later molbuilder's plan": (
        ("launch", "bench", "--mode", "direct"), "molbuilder/job-set@3",
        ("it says 'molbuilder/job-set@3'", *_LATER)),
    "summarize bench, no stage named, a plan of another schema": (
        ("summarize", "bench"), "molbuilder/bench-result@1",
        ("it says 'molbuilder/bench-result@1', a file of another schema",
         "this molbuilder reads molbuilder/job-set@2")),
}


@pytest.mark.parametrize("verb", list(_BENCH_VERBS))
def test_a_verb_says_a_file_it_cannot_read_at_the_command_lines_edge(
        verb, tmp_path, monkeypatch):
    """§ 6.1: the command line says a file it cannot read at its edge --
    ``Error: <the words>``, exit 1 -- a verb that never asked for it
    included: the benchmark's plan (`<NN>_<stage>/bench/job-set.json`) met
    by `launch bench` and `summarize bench` looking for the stage with a
    benchmark -- a later molbuilder's, which a launch does not act on
    (§ 6.1b), said in the later words alone; one of another schema.  THE
    SILENT FAILURE: the Python traceback both died of (2.86.0)."""
    typed, schema, words = _BENCH_VERBS[verb]
    calc = described(road_tree(tmp_path, monkeypatch))
    declare_bench(calc, {"mpi_np": [2], "omp_threads": [1]})
    r = jobset("prep", "bench", "coarse", "--bundle", calc, "--target",
               "this")
    assert r.exit_code == 0, r.output
    _set_schema(calc / "01_coarse" / "bench" / "job-set.json", schema)
    r = jobset(*typed, "--bundle", calc)
    assert r.exit_code == 1, r.output
    assert isinstance(r.exception, SystemExit), repr(r.exception)
    said = _said(r)
    for w in ("Error:", *words):
        assert w in said, (w, said)
    for way in _OLDER_WAYS:
        assert way not in said, (way, said)


# --------------------------------------------------------------------- #
#  A calculation's file of another version, at each door that meets it   #
# --------------------------------------------------------------------- #

def _later(schema: str):
    """The file as a later molbuilder wrote it: its writer's, stating the
    next major."""
    def made(path: Path) -> None:
        _set_schema(path, schema)
    return made


def _template_before_2_101(path: Path) -> None:
    """A template as molbuilder 2.100.0 wrote it (`template@2`,
    `archive/audits/2026-12-11-version-audit/setup.md`): its writer named,
    every item as it is -- the road's optimization holds neither of the two
    optical values whose unit 2.101.0 changed."""
    _set_schema(path, "molbuilder/template@2")
    text, n = re.subn(r'(?m)^written_by\s*=\s*"[^"]*"',
                      'written_by = "2.100.0"', path.read_text())
    assert n == 1, path
    path.write_text(text)


#: WHAT EACH JOB OF A PLAN CAME TO STATE AT `job-set@2` (2.101.0) -- what
#: its prep resolved, which a plan 2.100.0 prepared does not state.
_RESOLVED_SINCE_2_101 = ("group", "continues_from", "beside_deck",
                         "point_folders")


def _plan_before_2_101(path: Path) -> None:
    """A plan as molbuilder 2.100.0 prepared it (`job-set@1`): each job
    without what its prep came to resolve at 2.101.0, nor the release that
    prepared it, no writer stated."""
    plan = json.loads(path.read_text())
    plan["schema"] = "molbuilder/job-set@1"
    plan.pop("written_by", None)
    for job in plan["jobs"]:
        for key in _RESOLVED_SINCE_2_101:
            job.pop(key)
        job.pop("prepared_by", None)
    path.write_text(json.dumps(plan, indent=2))


def _plan_2_115_4(path: Path) -> None:
    """A plan as molbuilder 2.115.4 prepared a SIESTA vibration: its job
    saying a re-run of it does not continue (`resumes` false), before its
    force constants could continue over runs (2.116.0,
    `engines/vibration-siesta-run.md` § 6), and stating no release that
    prepared it (`prepared_by`, which came later) -- its other keys as
    today's."""
    plan = json.loads(path.read_text())
    plan["written_by"] = "2.115.4"
    for job in plan["jobs"]:
        job["resumes"] = False
        job.pop("prepared_by", None)
    path.write_text(json.dumps(plan, indent=2))


def _plan_2_119_1(path: Path) -> None:
    """A plan as molbuilder 2.119.1 prepared a SIESTA vibration: each job
    stating no release that prepared it (`prepared_by`), before its job
    wrote its result at every point (`engines/vibration-siesta-run.md`
    § 8) -- its other keys as today's."""
    plan = json.loads(path.read_text())
    plan["written_by"] = "2.119.1"
    for job in plan["jobs"]:
        job.pop("prepared_by", None)
    path.write_text(json.dumps(plan, indent=2))


def _composed_before_2_10(path: Path) -> None:
    """A composition record as molbuilder 2.9 wrote it
    (`slot-provenance@1`): its keys the same, its writer not stated."""
    record = json.loads(path.read_text())
    record["schema"] = "molbuilder/slot-provenance@1"
    record.pop("written_by", None)
    path.write_text(json.dumps(record, indent=2))


#: A CALCULATION'S FILE OF ANOTHER VERSION, a row each (§ 6.1's registry,
#: § 6.1b): the calculation it lies in -- the road's H2 optimization, or its
#: transport calculation (:func:`_transport`) -- the file, how a release
#: wrote it, and what that version is: ``later``, a later molbuilder's;
#: ``older``, read and acted on by key; ``plan``, a plan whose jobs lack
#: what launch acts on; ``citation``, a composition whose citation is left
#: out.
_VERSIONS = {
    "a description a later molbuilder wrote": (
        "optimization", "task.json", _later("molbuilder/task@3"), "later"),
    "a job request a later molbuilder wrote": (
        "optimization", "job-request.json",
        _later("molbuilder/job-request@2"), "later"),
    "a template 2.100.0 wrote": (
        "optimization", "*.template.toml", _template_before_2_101, "older"),
    "a template a later molbuilder wrote": (
        "optimization", "*.template.toml", _later("molbuilder/template@4"),
        "later"),
    "a plan 2.100.0 prepared": (
        "optimization", "job-set.json", _plan_before_2_101, "plan"),
    "a plan a later molbuilder wrote": (
        "optimization", "job-set.json", _later("molbuilder/job-set@3"),
        "later"),
    "its own warm-file list a later molbuilder wrote": (
        "optimization", "warm-files.toml", _later("molbuilder/warm-files@2"),
        "later"),
    "a composition record 2.9 composed": (
        "transport", "slot-provenance.json", _composed_before_2_10,
        "citation"),
}


@pytest.fixture
def typed(capsys):
    """`molbuilder <words>` as typed, by the command line's own door
    (`cli.main`): its exit, what it printed -- its notes apart -- and the
    notes it said after its answer, ``note: <words>`` (§ 6.1b;
    `support.road.typed_here`)."""
    def door(*words):
        got = typed_here(capsys, *words)
        return got.code, got.printed, got.notes
    return door


def _extended(calc: Path, typed):
    """`molbuilder describe --reuses` of the calculation (`engines/
    transport-reuse.md` § 3) -- an acting verb."""
    from molbuilder.projects import address
    return typed("describe", "--engine", "siesta", "--calculation",
                 "transport", "--bundle", "P/transport/T2", "--reuses",
                 address(calc))


def _verb(*words):
    """A `jobset` verb typed on the calculation."""
    def door(calc: Path, typed):
        return typed("jobset", *words, "--bundle", calc)
    return door


def _asked(route: str):
    """A route a page asks of the calculation -- by its folder or its
    address in the tree: its status, its answer, and the notes its answer
    carries (``X-Molbuilder-Said``, a JSON list)."""
    def door(calc: Path, typed):
        from molbuilder.projects import address
        got = served().get(route.format(folder=calc, address=address(calc)))
        return got.status_code, json.dumps(got.get_json()), said_of(got)
    return door


def _held(calc: Path):
    """The description and the job request as the folder holds them --
    what Task setup holds before an edit."""
    return (json.loads((calc / "task.json").read_text()),
            json.loads((calc / "job-request.json").read_text()))


def _saved(calc: Path, typed):
    """Task setup's Save of the records it holds (§ 8) -- an acting verb:
    its status, its answer, its notes."""
    client = served()
    task, request = _held(calc)
    got = client.post("/api/task-setup/save", json={
        "dest": str(calc), "text": json.dumps(task),
        "request_text": json.dumps(request),
        "read_as": read_as(calc, client)})
    return got.status_code, json.dumps(got.get_json()), said_of(got)


#: WHERE A PERSON MEETS IT, a door each: the calculation it opens
#: (``None``: the row's), the files it reads, the groups prepared besides
#: the first -- a transport calculation's device rung reads the composition
#: record through its points (`engines/transport.md` § 1.1) -- how it is
#: asked, and whether it acts (§ 6.1b: describe, prep, launch, Task setup's
#: Save) or reads.  A door is crossed with each row whose file it reads.
_DOORS = {
    "prep": (None, ("task.json", "job-request.json", "*.template.toml",
                    "warm-files.toml", "job-set.json"), (),
             _verb("prep", "task", "--group", "1", "--target", "this"),
             True),
    "the launch of what prep wrote": (
        None, ("job-set.json",), (),
        _verb("launch", "task", "--mode", "direct", "--dry-run"), True),
    "jobset status": (None, ("task.json", "job-request.json",
                             "*.template.toml", "job-set.json",
                             "slot-provenance.json"), ("2",),
                      _verb("status"), False),
    "the device's launch": (
        "transport", ("slot-provenance.json",), ("2", "3"),
        _verb("launch", "task", "--stage", "device", "--mode", "direct",
              "--dry-run"), True),
    "jobset summarize": ("transport", ("slot-provenance.json",), (),
                         _verb("summarize", "task"), False),
    "extending it": ("transport", ("*.template.toml", "slot-provenance.json"),
                     (), _extended, True),
    "the Results tab's report": (
        "transport", ("slot-provenance.json",), (),
        _asked("/api/transport/record?path={folder}"), False),
    "the Results tab's readings": (
        "transport", ("slot-provenance.json",), (),
        _asked("/api/transport/digest?path={folder}"), False),
    "the Transport tab's extension pick": (
        "transport", ("*.template.toml", "slot-provenance.json"), (),
        _asked("/api/transport/describe_attempt?path={address}"), False),
    "Task setup's folder": (
        None, ("*.template.toml", "slot-provenance.json"), (),
        _asked("/api/task-setup/folder?dir={folder}"), False),
    "Task setup's Save": (None, ("*.template.toml",), (), _saved, True),
}

#: WHAT A DOOR SAYS OF THE FILE IN ITS NOTES, by what its version is: the
#: version an older one was written as, a later one's words, a row's key.
_NOTED = {
    "older": ("written as molbuilder/template@2",),
    "plan": ("written as molbuilder/job-set@1",),
    "later": _LATER_READ,
    "citation": ("citation: before version 2",),
}


def _answered(status) -> bool:
    """A command's exit 0 or a page's 2xx."""
    return status == 0 or 200 <= status < 300


@pytest.mark.parametrize("row, door", [
    pytest.param(row, door, id=f"{row} -- {door}")
    for door, (_, reads, _, _, _) in _DOORS.items()
    for row, (_, file, *_) in _VERSIONS.items() if file in reads])
def test_a_calculations_file_of_another_version_at_each_door(
        row, door, tmp_path, monkeypatch, typed):
    """§ 6.1b: a calculation's file of another version is judged key by key
    at each door that meets it, never refused for its number.  A door that
    reads -- `status`, `summarize`, the Results tab, the Transport tab's
    pick, Task setup's folder -- reads it, its version said beside its
    answer: the command line's ``note:``, a page's notes.  A door that acts
    -- prep, launch, `describe --reuses`, Task setup's Save -- refuses a
    later molbuilder's file, which it cannot vouch for (its way on the
    molbuilder that wrote it), and acts on an older one by key: a template
    2.100.0 wrote is prepared and saved; a plan 2.100.0 prepared, whose
    jobs lack what launch sends, is refused by launch naming prep,
    which reads it and writes it whole; a composition 2.9 recorded, its
    citation left out, is refused naming a new transport calculation.  The
    refused file is named, once at most, and nothing is written over it.
    THE SILENT FAILURES: a calculation whose files mean what they meant
    unopenable (2.87.0 to 2.107.0); a later file acted on, or told an older
    one's way; a Python traceback or a server error where the person was
    owed the words."""
    from molbuilder.warmfiles import warm_list
    kind, pattern, made, version = _VERSIONS[row]
    opens, _, groups, ask, acts = _DOORS[door]
    if (opens or kind) == "transport":
        calc = _transport(tmp_path, monkeypatch)
    else:
        calc = described(road_tree(tmp_path, monkeypatch))
        if pattern == "job-set.json" or door == "jobset status":
            prep_groups(calc, 1)
    prep_groups(calc, *groups)
    if pattern == "warm-files.toml":
        (calc / pattern).write_text(
            Path(warm_list("siesta").path).read_text())
    path = next(calc.glob(pattern))
    made(path)
    before = path.read_bytes()
    status, said, notes = ask(calc, typed)
    noted = " | ".join(" ".join(n.split()) for n in notes)
    refused = acts and version in ("later", "plan", "citation")
    if door == "prep" and version == "plan":
        # PREP WRITES THE PLAN WHOLE: it reads an older one by key and
        # writes it current (§ 6.1b, *writing stays strict*).
        refused = False
    if not refused:
        # NOT REFUSED FOR THIS FILE: the door answers, or refuses for a
        # reason of its own that names no such file (`summarize` of a
        # calculation nothing has run in).
        assert _answered(status) or path.name not in said, (status, said)
        for w in _NOTED[version]:
            assert w in noted, (w, noted, said)
        if door == "prep" and version == "plan":
            plan = json.loads(path.read_text())
            assert plan["schema"] == "molbuilder/job-set@2", plan
            assert all(k in job for job in plan["jobs"]
                       for k in _RESOLVED_SINCE_2_101), plan
            return
        assert path.read_bytes() == before
        return
    assert not _answered(status), (status, said)
    words = {"later": _LATER,
             "plan": ("not stated before version 2",
                      "prepare it again (`molbuilder jobset prep`)"),
             "citation": ("citation", "describe a new transport calculation "
                          "of the same junction and run it")}[version]
    for w in words:
        assert w in said, (w, said)
    assert path.name in said, said
    assert said.count(str(path)) <= 1, said
    if version == "later":
        for way in _OLDER_WAYS:
            assert way not in said, (way, said)
    assert path.read_bytes() == before


def test_a_prep_of_another_group_keeps_a_job_an_older_molbuilder_prepared(
        tmp_path, monkeypatch, typed):
    """§ 6.1b, *Refused at acting*: a job an older molbuilder prepared
    states none of what launch sends -- the files beside its deck among
    them.  A prep of another group -- a stage added to an older
    calculation, whose first stage ran long ago -- keeps that job's row as
    it was, ``beside_deck`` null, and prepares its own; launching the older
    job is refused, naming prep.  The road's H2, its first group prepared
    by molbuilder 2.100.0.  THE SILENT FAILURE: every older calculation's
    next stage refused until its finished stages were prepared again."""
    calc = described(road_tree(tmp_path, monkeypatch))
    prep_groups(calc, 1)
    _plan_before_2_101(calc / "job-set.json")
    older = [j["name"] for j in
             json.loads((calc / "job-set.json").read_text())["jobs"]]
    status, said, _notes = typed("jobset", "prep", "task", "--group", "2",
                                 "--target", "this", "--bundle", calc)
    assert status == 0, said
    plan = json.loads((calc / "job-set.json").read_text())
    assert plan["schema"] == "molbuilder/job-set@2", plan
    kept = [j["name"] for j in plan["jobs"] if j["beside_deck"] is None]
    assert kept == older, plan
    assert len(plan["jobs"]) > len(older), plan
    r = jobset("launch", "task", "--group", "1", "--mode", "direct",
               "--dry-run", "--bundle", calc)
    said = _said(r)
    assert r.exit_code != 0, said
    for w in ("was prepared by a molbuilder before 2.101.0",
              "prepare it again (`molbuilder jobset prep`)"):
        assert w in said, (w, said)


def _launched_2_100(tmp_path, monkeypatch):
    """The road's H2: ``coarse`` prepared and launched here, its run left
    going; its plan then as molbuilder 2.100.0 prepared it, and
    ``medium``'s group prepared now, which keeps ``coarse``'s row as it
    was."""
    calc, _run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                calc):
        pass
    _plan_before_2_101(calc / "job-set.json")
    prep_groups(calc, 2)
    return calc, "coarse", "was prepared by a molbuilder before 2.101.0"


def _launched_2_115_4(tmp_path, monkeypatch):
    """The road's H2 vibration: ``freq`` prepared and launched here, its
    run failed at its activation; its plan then as molbuilder 2.115.4
    prepared it -- the person's stopped force constants, launched again on
    2.116.0 (`engines/vibration-siesta-run.md` § 6, step 2).  Its plan
    holds no `prepared_by` either, and its own sentence is said: the rule
    of `resumes` is asked first (`calculation.Calculation.older_prep`)."""
    calc, _run, _names = prepared_here(tmp_path, monkeypatch, "false",
                                       name="H2vib",
                                       calculation="vibration", stage="freq")
    r = jobset("launch", "task", "--stage", "freq", "--bundle", calc,
               "--mode", "direct", "--foreground", "--yes")
    assert r.exit_code == 1, r.output
    _plan_2_115_4(calc / "job-set.json")
    return calc, "freq", ("was prepared by an older molbuilder, whose job "
                          "does not continue a stopped run of it")


def _launched_2_119_1(tmp_path, monkeypatch):
    """The road's H2 vibration: ``freq`` prepared and launched here, its
    run failed at its activation; its plan then as molbuilder 2.119.1
    prepared it -- a job whose copied code does not write its result as it
    goes, launched again on this release
    (`engines/vibration-siesta-run.md` § 8)."""
    calc, _run, _names = prepared_here(tmp_path, monkeypatch, "false",
                                       name="H2vib",
                                       calculation="vibration", stage="freq")
    r = jobset("launch", "task", "--stage", "freq", "--bundle", calc,
               "--mode", "direct", "--foreground", "--yes")
    assert r.exit_code == 1, r.output
    _plan_2_119_1(calc / "job-set.json")
    return calc, "freq", ("was prepared by an older molbuilder, whose job "
                          "does not write its result as it goes")


@pytest.mark.parametrize("launched", [_launched_2_100, _launched_2_115_4,
                                      _launched_2_119_1],
                         ids=["no-files-beside-its-deck",
                              "vibration-not-continuing",
                              "vibration-not-writing-its-result"])
def test_a_launched_stage_an_older_molbuilder_prepared_waits_for_its_prep(
        tmp_path, monkeypatch, launched):
    """§ 6.1b, *Refused at acting*: a launched stage whose job an older
    molbuilder prepared -- its plan stating no files beside its deck
    (2.100.0, kept as it was by a prep of another group), a SIESTA
    vibration's stating a re-run of it does not continue (2.115.4,
    `engines/vibration-siesta-run.md` § 6), or a SIESTA vibration's
    stating no release that prepared it (2.119.1,
    `engines/vibration-siesta-run.md` § 8) -- launched again, warm or
    ``--cold``, is refused once, before any run is opened, with its group's
    prep line; where its group's next step is that launch, ``jobset
    status`` gives the prep instead; and Task setup's *Continues from* says
    the same sentence (`web/task-setup.md` § 5).  THE SILENT FAILURES: the launch again
    offering a cold launch that offered itself again (2.108.0); a SIESTA
    vibration 2.115.4 prepared, launched again on 2.116.0, its force
    constants continued into a deck its run's job code cannot read -- the
    finish refusing it after the hours it ran -- or started over from its
    first atom, Task setup saying its run left nothing; a SIESTA vibration
    2.119.1 prepared, launched again on this release, its older job code
    writing no result until its last call -- its spectrum unread through
    every day it waits in a queue."""
    from molbuilder.calculation import open as open_calculation
    from molbuilder.jobset.continuation import continues_said
    calc, stage, older = launched(tmp_path, monkeypatch)
    for cold in ((), ("--cold",)):
        r = jobset("launch", "task", "--stage", stage, *cold, "--mode",
                   "direct", "--dry-run", "--bundle", calc)
        said = _said(r)
        assert r.exit_code != 0, said
        assert "launched again warm" not in said, said
        for w in (older, "molbuilder jobset prep task --group 1"):
            assert w in said, (w, said)
    said = _said(jobset("status", "--bundle", calc))
    for w in (older, "molbuilder jobset prep task --group 1"):
        assert w in said, (w, said)
    opened = open_calculation(calc)
    column = " ".join(continues_said(opened.task, stage, calc=opened,
                                     template_text=opened.template_text))
    assert older in column and "left nothing" not in column, column


def test_a_template_is_met_at_prep_never_at_the_launch_of_what_prep_wrote(
        tmp_path, monkeypatch):
    """`job-system.md` § 3 and § 6.0 (the user, 2026-12-07: *"we want task
    to be template-independent after prep. that's the whole point of
    prep"*): a launch sends what prep wrote and reads no template -- what a
    stage continues from by default is its job's (`Job.continues_from`),
    and what changed since its prep a note.  Both groups prepared, the
    template then cut short, as a hand edit leaves it: group 1 goes as it
    was prepared, *not compared with what it was prepared with* said in the
    template reader's words; group 2's `medium` waits for the newest run of
    `coarse`, as its plan names it.  THE SILENT FAILURE: a prepared group
    refused at its launch for a template that no longer reads -- *what
    `coarse` continues from cannot be read*."""
    calc = described(road_tree(tmp_path, monkeypatch))
    prep_groups(calc, 1, 2)
    template = calc / "H2.template.toml"
    template.write_text(template.read_text() + '\n[item.mesh_cutoff\n')
    r = jobset("launch", "task", "--group", "1", "--mode", "direct",
               "--dry-run", "--bundle", calc)
    said = _said(r)
    assert r.exit_code == 0, said
    for w in ("WOULD start", "coarse: not compared with what it was "
              "prepared with", "H2.template.toml: not valid TOML",
              "this launch runs it as it was prepared"):
        assert w in said, (w, said)
    r = jobset("launch", "task", "--group", "2", "--mode", "direct",
               "--dry-run", "--bundle", calc)
    said = _said(r)
    assert "`medium` continues from the newest attempt of `coarse`" in said, \
        said
    assert "cannot be read" not in said, said


# --------------------------------------------------------------------- #
#  A later molbuilder's file: refused acting, never made again           #
# --------------------------------------------------------------------- #

def test_a_junction_a_later_molbuilder_composed_is_refused_never_composed_again(
        tmp_path, monkeypatch):
    """§ 6.1b and `engines/transport.md` § 1.1: a transport calculation's
    composed junction whose sidecar a later molbuilder wrote is refused at
    the next prep, which acts on it, in the later words -- never taken as no
    record and composed again over it.  THE SILENT FAILURE: the later
    molbuilder's junction quietly replaced by this one's composition
    (2.86.0 and 2.87.0's first part both)."""
    from molbuilder.runfiles import JUNCTION_FILE
    from molbuilder.sidecars.molstruct import SCHEMA_VERSION
    calc = _transport(tmp_path, monkeypatch)
    side = _set_sidecar_version(calc / JUNCTION_FILE, SCHEMA_VERSION + 1)
    before = side.read_bytes()
    r = prep_groups(calc, 1, taken=False)
    assert r.exit_code == 1, r.output
    assert isinstance(r.exception, SystemExit), repr(r.exception)
    said = _said(r)
    for w in (side.name, f"version {SCHEMA_VERSION + 1}", *_LATER):
        assert w in said, (w, said)
    assert side.read_bytes() == before


# --------------------------------------------------------------------- #
#  A results file, listed and opened                                     #
# --------------------------------------------------------------------- #

def _loose(name: str, body: dict):
    """A results file ``name`` holding ``body``, in a folder of the tree no
    calculation claims -- as a person copies one out."""
    def made(tmp_path, monkeypatch) -> Path:
        from conftest import point_the_one_door_at
        folder = point_the_one_door_at(tmp_path, monkeypatch.setenv) / "loose"
        folder.mkdir(parents=True)
        (folder / name).write_text(json.dumps(body))
        return folder / name
    return made


def _benchmark_plan(schema: str):
    """A benchmark's plan, `<NN>_<stage>/bench/job-set.json`, prepared on
    the road and then of ``schema``."""
    def made(tmp_path, monkeypatch) -> Path:
        calc = described(road_tree(tmp_path, monkeypatch))
        declare_bench(calc, {"mpi_np": [2], "omp_threads": [1]})
        r = jobset("prep", "bench", "coarse", "--bundle", calc, "--target",
                   "this")
        assert r.exit_code == 0, r.output
        plan = calc / "01_coarse" / "bench" / "job-set.json"
        _set_schema(plan, schema)
        return plan
    return made


def _transport_description(schema: str):
    """A transport calculation's description, `task.json` at its root, as
    `molbuilder describe` writes it on the road, then of ``schema``."""
    def made(tmp_path, monkeypatch) -> Path:
        from support.junction import bridged_chain
        junction = {**bridged_chain(),
                    "info": {"calculation": {"contract": {}}}}
        tree = road_tree(tmp_path, monkeypatch, structure=junction)
        calc = described(tree, calculation="transport", name="T")
        _set_schema(calc / "task.json", schema)
        return calc / "task.json"
    return made


#: A FILE THE RESULTS TAB LISTS THAT DOES NOT READ, a row each: how it is
#: made -- below its family's floor (§ 6.1b, *the floor*), or of
#: another schema -- the parser that claims it, and the words its reader
#: refuses it in.
_RESULTS_THAT_DO_NOT_READ = {
    "a transport result below its floor": (
        _loose("T.transport.json",
               {"schema": "molbuilder/transport-result@18"}),
        "transport-json",
        ("written as molbuilder/transport-result@18, before version 19",
         "when this file took its present layout and names",
         "jobset summarize task writes it again")),
    "a displacement sweep of another schema": (
        _loose("V.fc-sweep.json", {"schema": "molbuilder/run-points@1"}),
        "fc-sweep-json",
        ("it says 'molbuilder/run-points@1', a file of another schema",
         "this molbuilder reads molbuilder/fc-displacement-sweep@2")),
    "a run of points' index of another schema": (
        _loose("V_01_freq.points.json",
               {"schema": "molbuilder/run-notified@1"}),
        "run-points-json",
        ("it says 'molbuilder/run-notified@1', a file of another schema",
         "this molbuilder reads molbuilder/run-points@1")),
    "a run's notification record of another schema": (
        _loose("notified.json",
               {"schema": "molbuilder/run-points@1", "sent": []}),
        "run-notified-json",
        ("it says 'molbuilder/run-points@1', a file of another schema",
         "this molbuilder reads molbuilder/run-notified@1")),
    "a benchmark's plan of another schema": (
        _benchmark_plan("molbuilder/bench-result@1"),
        "job-set-sweep",
        ("it says 'molbuilder/bench-result@1', a file of another schema",
         "this molbuilder reads molbuilder/job-set@2")),
    "a transport calculation's description of another schema": (
        _transport_description("molbuilder/job-request@1"),
        "transport-task",
        ("it says 'molbuilder/job-request@1', a file of another schema",
         "this molbuilder reads molbuilder/task@2")),
}


@pytest.mark.parametrize("row", list(_RESULTS_THAT_DO_NOT_READ))
def test_a_results_file_that_does_not_read_is_listed_and_says_why(
        row, tmp_path, monkeypatch):
    """§ 6.1 (*the Results tab still lists a file*) and `model/parse.md`
    § 6 (a parser claims its file by its name -- a benchmark's plan by its
    name and its place, a transport calculation's description by its name
    and its kind, never its version -- and refuses on parse): a results
    file that does not read -- one below its family's floor (§ 6.1b), one
    of another schema -- is listed with the parser that reads its kind
    (`/api/results/dir`), and opened says its reader's words: what it
    found, what this molbuilder reads, and, below the floor, the way on
    (`postprocess.parse`).  THE SILENT FAILURE: the file listed as no
    parser's, and opened *No registered file parser knows how to handle*
    it (2.86.0 and 2.87.0's first part both)."""
    from molbuilder.persist import FileRefused
    from molbuilder.postprocess import parse
    made, parser, words = _RESULTS_THAT_DO_NOT_READ[row]
    path = made(tmp_path, monkeypatch)
    got = served().get("/api/results/dir",
                        query_string={"path": path.parent})
    assert got.status_code == 200, got.get_json()
    listed = {f["name"]: f for f in got.get_json()["files"]}
    assert listed[path.name]["parser"] == parser, listed[path.name]
    with pytest.raises(FileRefused) as refused:
        parse(path)
    said = str(refused.value)
    assert "No registered file parser" not in said, said
    for w in words:
        assert w in said, (w, said)


#: A RESULTS FILE A LATER MOLBUILDER WROTE, a row each: how it is made --
#: the road's own, of the next major -- and the parser that claims it.
_RESULTS_OF_A_LATER_VERSION = {
    "a benchmark's plan": (_benchmark_plan("molbuilder/job-set@3"),
                           "job-set-sweep", "molbuilder/job-set@3"),
    "a transport calculation's description": (
        _transport_description("molbuilder/task@3"), "transport-task",
        "molbuilder/task@3"),
}


@pytest.mark.parametrize("row", list(_RESULTS_OF_A_LATER_VERSION))
def test_a_results_file_a_later_molbuilder_wrote_opens_its_version_said(
        row, tmp_path, monkeypatch):
    """§ 6.1b: a results file a later molbuilder wrote is listed with the
    parser of its kind and opens, read for the keys this molbuilder knows,
    its version said -- under a script's cell, as a warning.  THE SILENT
    FAILURE: a later molbuilder's file refused whole for its number
    (2.86.0 to 2.107.0)."""
    import warnings
    from molbuilder.postprocess import parse
    made, parser, schema = _RESULTS_OF_A_LATER_VERSION[row]
    path = made(tmp_path, monkeypatch)
    got = served().get("/api/results/dir",
                        query_string={"path": path.parent})
    listed = {f["name"]: f for f in got.get_json()["files"]}
    assert listed[path.name]["parser"] == parser, listed[path.name]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert parse(path) is not None
    said = " | ".join(str(w.message) for w in caught)
    for w in (schema, *_LATER_READ):
        assert w in said, (w, said)


def test_a_later_record_handed_back_whole_says_so(tmp_path, monkeypatch):
    """§ 6.1b, *Reading*: a record a parser hands back whole -- the
    displacement sweep's, as a script's `postprocess.parse` gets it -- of a
    later molbuilder holds what this molbuilder does not know as written,
    and says so, never that it is not read.  THE SILENT FAILURE (2.108.0):
    *the keys this molbuilder does not know are not read*, and the key in
    the payload."""
    import warnings
    from molbuilder.postprocess import parse
    path = _loose("V.fc-sweep.json", {
        "schema": "molbuilder/fc-displacement-sweep@3",
        "molbuilder_version": "2.200.0", "a_key_of_a_later_molbuilder": 1,
    })(tmp_path, monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = parse(path)
    said = " | ".join(str(w.message) for w in caught)
    assert "handed back as written" in said, said
    assert "are not read" not in said, said
    assert got.payload["a_key_of_a_later_molbuilder"] == 1, got.payload


def test_the_sweep_page_says_a_record_it_cannot_read_in_its_readers_words(
        tmp_path, monkeypatch):
    """`web/results.md` § 0.2 and § 6.1: the Results tab's displacement-
    sweep page reads its record through the server's reader
    (`/api/spectra/sweep`, the registry's `fc-sweep-json`), so a record
    that does not read -- another schema -- is the page's refusal in its
    reader's words, a 400.  THE SILENT FAILURE: the page reading the file's
    text itself and drawing what is no sweep's record as one (2.87.0's
    first part)."""
    path = _loose("V.fc-sweep.json",
                  {"schema": "molbuilder/run-points@1"})(tmp_path, monkeypatch)
    got = served().get("/api/spectra/sweep", query_string={"path": path})
    body = got.get_json()
    assert got.status_code == 400, body
    for w in ("it says 'molbuilder/run-points@1', a file of another schema",
              "this molbuilder reads molbuilder/fc-displacement-sweep@2"):
        assert w in body["error"], (w, body)


# --------------------------------------------------------------------- #
#  A data file of another schema, a folder, or no NetCDF at all          #
# --------------------------------------------------------------------- #

#: EACH DATA FILE'S SCHEMA, as its writer states it (its module's constant).
_SCHEMAS = {
    "spectra-data": ("molbuilder.spectra.datafile", "DATA_SCHEMA"),
    "optical-data": ("molbuilder.spectra.optical_data", "DATA_SCHEMA"),
    "raman-view": ("molbuilder.spectra.raman", "RAMAN_SCHEMA"),
    "run-steps": ("molbuilder.stepsdata", "DATA_SCHEMA"),
}


def _schema(name: str) -> str:
    import importlib
    module, constant = _SCHEMAS[name]
    return getattr(importlib.import_module(module), constant)


#: A FILE HANDED TO A READER OF ANOTHER SCHEMA, a row each (§ 6.1b, a
#: refusal of another schema): the reader a person's script takes
#: (`molbuilder.postprocess`), what of the carried CO2 it is handed -- a
#: file of its run, the Raman view its export writes, or the run's folder
#: (``""``) -- the schema that file says and the one the reader reads
#: (``None``: what is no data file at all).
_ANOTHER_SCHEMA = {
    "the optical calls' file read as the result's data file": (
        "read_spectra_data", "CO2.optical.nc", "optical-data",
        "spectra-data"),
    "the result's data file read as the optical calls'": (
        "read_optical_data", "CO2.spectra.nc", "spectra-data",
        "optical-data"),
    "the result's data file read as a Raman view": (
        "read_raman_data", "CO2.spectra.nc", "spectra-data", "raman-view"),
    "a Raman view read as the runs' steps": (
        "read_steps_data", "CO2.raman.nc", "raman-view", "run-steps"),
    "the result read as the optical calls' data file": (
        "read_optical_data", "CO2.spectra.json", None, None),
    "the run's folder read as the result's data file": (
        "read_spectra_data", "", None, None),
}


@pytest.mark.parametrize("row", list(_ANOTHER_SCHEMA))
def test_a_data_file_of_another_schema_is_named_as_what_it_is(
        row, isolated_projects_root, tmp_path):
    """§ 6.1b (a file of another schema refused; `model/datafiles.md` § 3a,
    *A file read back by one door*): a file a reader is handed that is of
    another schema
    says what it says it is -- a file of another schema -- and what the
    reader reads, and no way on, which would send a person to run a
    vibration again, or export again, for a file that was never that
    reader's; a file that is no NetCDF at all is refused in the reader's
    own kind, in the NetCDF library's words; a folder is said a folder, by
    the path as given, and to name the data file in it (`ncdata.opened`).
    Each a refusal of the one mark the two edges say, `persist.FileRefused`.
    THE FILES the road writes: the carried CO2 (`engines/vibration-frames.md`
    § 6.1) as the example notebook copies it, and the Raman view its export
    writes at 633 nm.  THE SILENT FAILURES (to 2.94.1): another schema's
    file told the reader's family's way on (*run the vibration again*, *its
    export writes it again*); a JSON file handed to a data file's reader
    escaping as the NetCDF library's bare `OSError`, which no edge says; a
    run's folder said *does not open as a NetCDF file ... cut short*, its
    path gone."""
    from molbuilder import postprocess
    from molbuilder.persist import FileRefused
    from support.real_runs import carried
    reader, name, says, reads = _ANOTHER_SCHEMA[row]
    calc = carried(isolated_projects_root, "CO2")
    run = calc / "01_freq" / "run-0"
    path = run / name if name else run
    if name.endswith(".raman.nc"):
        path = postprocess.export(calc, tmp_path / "out",
                                  laser_nm=633.0).path / name
    try:
        getattr(postprocess, reader)(path)
    except Exception as exc:                            # noqa: BLE001
        refused = exc
    else:
        pytest.fail(f"{reader} read {path}")
    said = str(refused)
    assert isinstance(refused, FileRefused), repr(refused)
    words = ((f"it says '{_schema(says)}', a file of another schema",
              f"this molbuilder reads {_schema(reads)}") if says else
             (f"{name} does not open as a NetCDF file", "it is no data file")
             if name else
             (f"{path} is a folder, not a data file",
              "name the data file in it"))
    for w in words:
        assert w in said, (w, said)
    for way in (*_OLDER_WAYS, *_LATER):
        assert way not in said, (way, said)


# --------------------------------------------------------------------- #
#  The machine's records and prep's: read by key, a later one not acted  #
# --------------------------------------------------------------------- #

def _as_2_10_wrote_it(path: Path) -> None:
    """A machine record as molbuilder 2.10.0 wrote it (`environment@2`,
    `archive/audits/2026-12-11-version-audit/setup.md`): its scheduler a
    word, the kind's name, no writer stated."""
    record = json.loads(path.read_text())
    record["schema"] = "molbuilder/environment@2"
    record["scheduler"] = record["scheduler"]["kind"]
    record.pop("written_by", None)
    path.write_text(json.dumps(record, indent=2))


def _later_machine(path: Path) -> None:
    """A machine record a later molbuilder wrote: its writer's, of the next
    major."""
    _set_schema(path, "molbuilder/environment@4")


def _this_machines(made, *, another: bool, target=None):
    """THIS MACHINE'S RECORD made by ``made``, another machine's on file
    when ``another`` -- probed there, copied here -- and the calculation's
    first prep, naming ``target`` or none."""
    def asked(tmp_path, monkeypatch, typed):
        from molbuilder.config_dir import ensure_private_dir
        from molbuilder.scheduler import machine_scope_path
        from molbuilder.scheduler.record import named_environment_path
        calc = described(road_tree(tmp_path, monkeypatch))
        here = Path(machine_scope_path())
        named = target not in (None, "this")
        if another or named:
            there = named_environment_path("sol")
            ensure_private_dir(there.parent)
            there.write_bytes(here.read_bytes())
        made(named_environment_path(target) if named else here)
        return typed("jobset", "prep", "task", "--group", "1", "--bundle",
                     calc, *(("--target", target) if target else ()))
    return asked


def _named_machine(made, verb: str):
    """ANOTHER MACHINE'S RECORD, `sol`'s -- probed there, copied here --
    made by ``made``, this machine's own reading; asked by ``verb``:
    `jobset machines`, or the calculation's first prep naming no
    machine."""
    def asked(tmp_path, monkeypatch, typed):
        from molbuilder.config_dir import ensure_private_dir
        from molbuilder.scheduler import machine_scope_path
        from molbuilder.scheduler.record import named_environment_path
        calc = described(road_tree(tmp_path, monkeypatch))
        there = named_environment_path("sol")
        ensure_private_dir(there.parent)
        there.write_bytes(Path(machine_scope_path()).read_bytes())
        made(there)
        if verb == "machines":
            return typed("jobset", "machines")
        return typed("jobset", "prep", "task", "--group", "1", "--bundle",
                     calc)
    return asked


def _at_envs_init(made):
    """THIS MACHINE'S RECORD made by ``made``, met by `molbuilder envs
    init-config`, which keeps a record that is there."""
    def asked(tmp_path, monkeypatch, typed):
        from molbuilder.scheduler import machine_scope_path
        road_tree(tmp_path, monkeypatch)
        made(Path(machine_scope_path()))
        return typed("envs", "init-config", "--activation", "conda activate",
                     "--yes")
    return asked


def _the_calculations(name: str, made):
    """THE CALCULATION'S OWN RECORD ``name`` -- its copy of its machine's
    record, or prep's record of what each stage was prepared with -- made
    by ``made`` after its first prep, or text that is not JSON (``None``);
    asked by `jobset status`."""
    def asked(tmp_path, monkeypatch, typed):
        calc = described(road_tree(tmp_path, monkeypatch))
        prep_groups(calc, 1)
        if made is None:
            (calc / name).write_text("{ not JSON")
        else:
            made(calc / name)
        return typed("jobset", "status", "--bundle", calc)
    return asked


#: A RECORD OF THE MACHINE OR OF PREP, a row each (§ 6.1b; `configuration.md`
#: § 5): how it is met, whether it is refused, the words said -- in the
#: answer, and among the notes -- and the words not said anywhere.
_RECORDS = {
    "this machine's, 2.10.0's, at prep": (
        _this_machines(_as_2_10_wrote_it, another=False, target="this"),
        False, (),
        ("scheduler: before version 3, it was a word, the scheduler's kind "
         "-- read as that kind's block",),
        ("does not read", "probe --write")),
    "this machine's, a later molbuilder's, at the question of machines": (
        _this_machines(_later_machine, another=True), True,
        ("this machine's record does not read",
         "it says 'molbuilder/environment@4'", *_LATER), (),
        ("This machine has no record yet", "probe --write")),
    "this machine's, a later molbuilder's, the only one": (
        _this_machines(_later_machine, another=False), True,
        ("it says 'molbuilder/environment@4'", *_LATER), (),
        ("probe --write",)),
    "this machine's, a later molbuilder's, at envs init-config": (
        _at_envs_init(_later_machine), False, (),
        ("molbuilder/environment@4", *_LATER_READ), ("does not read",)),
    "a named machine's, a later molbuilder's, in the machines listing": (
        _named_machine(_later_machine, "machines"), False, ("sol",),
        ("molbuilder/environment@4", *_LATER_READ),
        ("cannot be read", "write it again")),
    "a named machine's, a later molbuilder's, at the question of machines": (
        _named_machine(_later_machine, "prep"), True,
        ("sol's record does not read", "it says 'molbuilder/environment@4'",
         *_LATER), (),
        ("probe --write --name sol",)),
    "a named machine's, a later molbuilder's": (
        _this_machines(_later_machine, another=True, target="sol"), True,
        ("--target 'sol' names a record that cannot be read",
         "it says 'molbuilder/environment@4'", *_LATER), (),
        ("probe --write",)),
    "the calculation's copy, 2.10.0's": (
        _the_calculations("environment.json", _as_2_10_wrote_it), False,
        ("ready to launch",),
        ("scheduler: before version 3, it was a word",),
        ("cannot be read", "prep anew")),
    "the calculation's copy, a later molbuilder's": (
        _the_calculations("environment.json", _later_machine), False,
        ("ready to launch",), ("molbuilder/environment@4", *_LATER_READ),
        ("cannot be read", "prep anew")),
    "the calculation's copy, not JSON": (
        _the_calculations("environment.json", None), True,
        ("this calculation's record of its machine cannot be read",
         "invalid JSON", "Go back to the state saved before the "
         "calculation's first prep"), (),
        ("ready to launch",)),
    "prep's record of each stage, a later molbuilder's": (
        _the_calculations("prepared-with.json",
                          _later("molbuilder/prepared-with@3")), False,
        (), ("molbuilder/prepared-with@3", *_LATER_READ),
        ("give it back", "prepare every group again", "not compared")),
}


@pytest.mark.parametrize("row", list(_RECORDS))
def test_a_record_of_the_machine_or_of_prep_is_read_by_key_and_a_later_one_not_acted_on(
        row, tmp_path, monkeypatch, typed):
    """§ 6.1b and `configuration.md` § 5: a machine's record, or prep's
    record of what each stage was prepared with, is read by key where it is
    met -- `jobset status`, `jobset machines`, `envs init-config`, prep --
    one 2.10.0 wrote its scheduler a word, read as that kind's block, said;
    one a later molbuilder wrote read for what this one knows, said -- and
    the verb that acts on a machine's record, prep, refuses a later one in
    the later words alone; a record that does not read at all is said in
    its reader's words with its way on.  THE SILENT FAILURES: *This machine
    has no record yet* said of a record that is there, and *ready to
    launch* of a calculation whose machine cannot be read (2.86.0); a
    machine whose record means what it meant refused for its number
    (2.86.0 to 2.107.0); a later molbuilder's record told to be probed,
    mended or prepared again by this one."""
    asked, refused, words, noted, not_words = _RECORDS[row]
    status, said, notes = asked(tmp_path, monkeypatch, typed)
    noted_text = " | ".join(" ".join(n.split()) for n in notes)
    assert (status != 0) is refused, (status, said)
    for w in words:
        assert w in said, (w, said)
    for w in noted:
        assert w in noted_text, (w, noted_text)
    for w in not_words:
        assert w not in said, (w, said)


# --------------------------------------------------------------------- #
#  A page that opens a calculation opens it, saying what it read         #
# --------------------------------------------------------------------- #

#: A CALCULATION'S COPY OF ITS MACHINE'S RECORD, a row each: how it is made
#: -- as 2.10.0 or a later molbuilder wrote it, which a page reads, or text
#: that is not JSON, which it does not -- the words the page says where
#: what it reads would be (``()``: nothing), and the words among its notes.
_MACHINE_COPIES = {
    "2.10.0's": (_as_2_10_wrote_it, (),
                 ("scheduler: before version 3, it was a word",)),
    "a later molbuilder's": (_later_machine, (),
                             ("molbuilder/environment@4", *_LATER_READ)),
    "not JSON": (None, ("this calculation's record of its machine cannot "
                        "be read", "invalid JSON"), ()),
}


def _prepared_h2(tmp_path, monkeypatch) -> Path:
    """The road's H2, its first group prepared."""
    calc = described(road_tree(tmp_path, monkeypatch))
    prep_groups(calc, 1)
    return calc


#: A PAGE THAT OPENS A CALCULATION: the calculation, the route the page
#: asks and how it names the calculation -- its folder, or its address in
#: the tree -- and where its answer says what does not read
#: (`web/results.md` § 2.4, `web/task-setup.md` § 11, `engines/transport-reuse.md`
#: § 3: the ladder, or the pick's summary).
_CALCULATION_PAGES = {
    "the Results tab": (_prepared_h2, "/api/results/dir", "path",
                        lambda body: body["ladder"].get("unread")),
    "Task setup": (_prepared_h2, "/api/task-setup/folder", "dir",
                   lambda body: body["ladder"].get("error")),
    "the Transport tab's extension pick": (
        _transport, "/api/transport/describe_attempt", "address",
        lambda body: body["summary"]),
    "the Results tab's transport report": (
        _transport, "/api/transport/record", "path",
        lambda body: " ".join(str(st.get("detail") or "")
                              for st in body["record"]["stages"])),
}


@pytest.mark.parametrize("copy", list(_MACHINE_COPIES))
@pytest.mark.parametrize("page", list(_CALCULATION_PAGES))
def test_a_page_opens_a_calculation_whatever_its_machine_copy(
        page, copy, tmp_path, monkeypatch):
    """§ 6.1 (*a door answers more gently by design*: Task setup still opens
    a folder, the Results tab still lists a file, the Transport tab's pick
    says what it cannot read) and § 6.1b: a calculation opens on the
    Results tab, in Task setup, at the Transport tab's pick and as the
    Results tab's transport report -- 200 -- whatever its copy of its
    machine's record: one of another version read, its version among the
    answer's notes; one that does not read said in its words where what it
    reads would be: the ladder, the pick's status line, each rung's state.
    THE SILENT FAILURE: each page refusing the whole calculation (400) for
    its machine's record, where 2.86.0 opened it (2.87.0's first part)."""
    from molbuilder.projects import address
    from molbuilder.scheduler.record import calculation_record
    make, route, named_by, answered = _CALCULATION_PAGES[page]
    made, words, noted = _MACHINE_COPIES[copy]
    calc = make(tmp_path, monkeypatch)
    if made is None:
        calculation_record(calc).write_text("{ not JSON")
    else:
        made(calculation_record(calc))
    query = ({"path": address(calc)} if named_by == "address"
             else {named_by: calc})
    got = served().get(route, query_string=query)
    body = got.get_json()
    assert got.status_code == 200, body
    said = " ".join(str(answered(body) or "").split())
    for w in words:
        assert w in said, (w, said)
    if not words:
        assert "cannot be read" not in json.dumps(body), body
    notes = " | ".join(said_of(got))
    for w in noted:
        assert w in notes, (w, notes)


# --------------------------------------------------------------------- #
#  Words that named the wrong thing                                      #
# --------------------------------------------------------------------- #

def test_stopping_a_job_whose_file_does_not_read_says_so(tmp_path):
    """`job-system.md` § 6.0a: `jobs stop <id>` of a job whose address is on
    file and does not read -- a file of another schema -- says the file's
    words.  THE SILENT FAILURE: *no job <id> is on file* said of a file
    that is there (2.86.0)."""
    from molbuilder.config_dir import jobs_dir
    jobs_dir().mkdir(parents=True, exist_ok=True)
    (jobs_dir() / "host-123.json").write_text(json.dumps(
        {"schema": "molbuilder/run-launch@1", "id": "host-123"}))
    r = molbuilder("jobs", "stop", "host-123", "--yes")
    assert r.exit_code == 1, r.output
    said = _said(r)
    assert "no job host-123 is on file" not in said, said
    for w in ("it says 'molbuilder/run-launch@1', a file of another schema",
              "host-123.json"):
        assert w in said, (w, said)


#: A LAUNCHED JOB'S RUN THAT DOES NOT READ, a row each: the file that does
#: not read -- its calculation's description, the run's own record -- made
#: so, and the words `jobs status` says of the run in.
_A_JOBS_RUN = {
    "its calculation's description": (
        lambda calc, run: (calc / "task.json").write_text("{ not JSON"),
        ("unreadable", "its calculation does not read", "invalid JSON")),
    "the run's own record": (
        lambda calc, run: _set_schema(run / "calcdir.json",
                                      "molbuilder/run-launch@1"),
        ("unreadable", "calcdir.json", "it says 'molbuilder/run-launch@1'",
         "a file of another schema")),
}


@pytest.mark.parametrize("row", list(_A_JOBS_RUN))
def test_jobs_status_says_a_run_that_does_not_read_in_its_words(
        row, tmp_path, monkeypatch):
    """`job-system.md` § 6.0a: `molbuilder jobs status` says a launched job
    whose run cannot be read -- its calculation's description, or the run's
    own record, does not read -- as unreadable, in the file's words.  The
    job is the road's (`support.road.prepared_here`), launched and left
    going in its activation.  THE SILENT FAILURE: *its launch record names
    no run of ours* said of the run its launch made."""
    make, words = _A_JOBS_RUN[row]
    calc, run, _names = prepared_here(tmp_path, monkeypatch, "sleep 60;")
    with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                calc) as job:
        make(calc, run)
        r = molbuilder("jobs", "status")
    said = " ".join(" ".join(job_lines(r.output, job.id)).split())
    for w in words:
        assert w in said, (w, said)
    assert "names no run of ours" not in said, said


def _results_tab_said(tmp_path, monkeypatch, run_of_calc):
    """What the Results tab says of a run whose own record does not read:
    the folder answer's trail and its place's words (`/api/results/dir`)."""
    calc = described(road_tree(tmp_path, monkeypatch))
    prep_groups(calc, 1)
    run = calc / "01_coarse" / "run-0"
    run_of_calc(run)
    got = served().get("/api/results/dir", query_string={"path": run})
    body = got.get_json()
    assert got.status_code == 200, body
    return [" ".join(body["attempts"]), str(body["place"]["says"])]


def _frameset_said(tmp_path, monkeypatch, run_of_calc):
    """What `molbuilder frameset from-mode` says of a vibration's run whose
    own record does not read (`engines/vibration-frames.md` § 4)."""
    calc = described(road_tree(tmp_path, monkeypatch, engine="pyscf"),
                     calculation="vibration", engine="pyscf")
    prep_groups(calc, 1)
    run = calc / "01_freq" / "run-0"
    run_of_calc(run)
    r = molbuilder("frameset", "from-mode", run, "--mode", "1",
                   "--temperature", "300", "--out", calc.parent / "m.xyz")
    assert r.exit_code == 1, r.output
    assert isinstance(r.exception, SystemExit), repr(r.exception)
    return [_said(r)]


#: WHERE A RUN'S FOLDER IS SAID: the Results tab, and the frame-set door.
_A_RUNS_FOLDER = {
    "the Results tab": _results_tab_said,
    "frameset from-mode": _frameset_said,
}


@pytest.mark.parametrize("door", list(_A_RUNS_FOLDER))
def test_a_folder_whose_record_does_not_read_is_said_so(
        door, tmp_path, monkeypatch):
    """`project-layout.md` § 1.4a and `web/results.md` § 0.1: a folder whose
    own record, its `calcdir.json`, does not read -- a file of another
    schema -- is said as that, in its reader's words, wherever the folder is
    asked what it is: the Results tab's trail and the words its page shows
    for the folder (`place.says`), and the frame-set door.  THE SILENT
    FAILURE: *not marked as part of a calculation* said of a run whose
    record is there (2.86.0 and 2.87.0's first part both, the page's note
    among them)."""
    sentences = _A_RUNS_FOLDER[door](
        tmp_path, monkeypatch,
        lambda run: _set_schema(run / "calcdir.json",
                                "molbuilder/run-launch@1"))
    for said in sentences:
        assert "not marked as part of a calculation" not in said, said
        for w in ("calcdir.json", "does not read",
                  "it says 'molbuilder/run-launch@1'"):
            assert w in said, (w, said)


#: A HAND-OVER THAT DOES NOT READ, a row each: what its file holds, the
#: words Task setup's folder says it in, and the words it does not.
_HAND_OVERS = {
    "not JSON": ("{ not JSON", ("task.1st.json", "invalid JSON",
                                "hand it over again from the tab that made "
                                "it"), ()),
    "of another schema": (
        "molbuilder/task@2", ("task.1st.json",
                              "it says 'molbuilder/task@2', a file of "
                              "another schema"), (*_LATER,)),
}


@pytest.mark.parametrize("row", list(_HAND_OVERS))
def test_a_hand_over_that_does_not_read_is_said_with_its_way_on(
        row, isolated_projects_root):
    """§ 6.1's registry (*a hand-over, `task.1st.json`*) and
    `web/handover-procedure.md` § 2: a hand-over that does not read -- not
    JSON, or a file of another schema -- is said by Task setup's folder in
    its reader's words, with its way on where it has one: handed over again
    from its tab, which replaces it whole.  The hand-over is the road's
    (`support.road.handed_over`, as the page sends it).  THE SILENT
    FAILURE: the reader's words with no way on (2.86.0 and 2.87.0's first
    part both)."""
    from support.envelope import envelope
    from support.road import fresh_calc_dir, handed_over
    text, words, not_words = _HAND_OVERS[row]
    folder = fresh_calc_dir(isolated_projects_root, species=["H"])
    client = served()
    handed_over(client, folder, dict(
        structure=envelope(["H", "H"], [[0, 0, 0], [0, 0, 0.74]]),
        engine="siesta", calculation="optimization", name="probe",
        params={"system_label": "probe"}))
    if text.startswith("molbuilder/"):
        _set_schema(folder / "task.1st.json", text)
    else:
        (folder / "task.1st.json").write_text(text)
    got = client.get("/api/task-setup/folder", query_string={"dir": folder})
    body = got.get_json()
    assert got.status_code == 200, body
    said = " ".join(str((body["handover"] or {}).get("error")).split())
    for w in words:
        assert w in said, (w, said)
    for w in not_words:
        assert w not in said, (w, said)


#: THE PERSON'S REPORT-CARD LAYOUT THAT DOES NOT READ, a row each: what it
#: holds, the words it is refused in, and the words it is not.
_REPORT_CARD_COPIES = {
    "not JSON": (
        "{ not JSON", ("invalid JSON", "move it aside"), ()),
    "of another schema": (
        json.dumps({"schema": "molbuilder/run-notified@1"}),
        ("it says 'molbuilder/run-notified@1', a file of another schema",),
        (*_LATER,)),
}


@pytest.mark.parametrize("copy", list(_REPORT_CARD_COPIES))
def test_a_report_card_layout_that_does_not_read_says_its_way_on(
        copy, tmp_path):
    """`configuration.md` § 3.1 and `run-reports.md` § 4.1c: the person's
    `report-cards.json` that does not read -- not JSON, a file of another
    schema -- is refused with its reader's words, the page asking for the
    cards hearing it as a refusal, never a server's fault.  THE SILENT
    FAILURE: the path and the reason with no way on, answered 500
    (2.86.0)."""
    from molbuilder.report_cards import layout_path
    text, words, not_words = _REPORT_CARD_COPIES[copy]
    layout_path().parent.mkdir(parents=True, exist_ok=True)
    layout_path().write_text(text)
    got = served().get("/api/notify/reports")
    body = got.get_json()
    assert got.status_code == 400, body
    said = body["error"]
    for w in ("report-cards.json", *words):
        assert w in said, (w, said)
    for w in not_words:
        assert w not in said, (w, said)


# --------------------------------------------------------------------- #
#  The doors that said a class name, or the file twice                   #
# --------------------------------------------------------------------- #

def test_a_vibration_result_that_does_not_read_is_named_once(
        tmp_path, monkeypatch):
    """`engines/vibration.md` § 6.1, `execution/job-contracts.md` § 6.1b
    (*the floor*): a vibration result written before its floor, version 9
    -- by 2.13.0, at its version 8 -- is refused in its reader's words,
    the file named once, at `frameset from-mode`, `/api/spectra/frameset`
    and `jobset export`.  The road: the H2 vibration launched here, its run
    writing that file and then failing at its activation -- a run that
    ended, so its result is read (`running-a-job.md` § 4.2; a run that
    finished is not reachable without its engine).  THE SILENT FAILURE:
    *V.spectra.json: V.spectra.json: …* (2.86.0)."""
    from molbuilder.runfiles import ROLE_SPECTRA, compose
    name = compose("H2", ROLE_SPECTRA)
    held = tmp_path / "written-by-2.13.0.json"
    held.write_text(json.dumps({"schema_version": 8,
                                "molbuilder_version": "2.13.0"}))
    calc, run, _names = prepared_here(
        tmp_path, monkeypatch, f"cp {held} {name}; false;", name="H2",
        calculation="vibration", stage="freq", engine="pyscf")
    r = jobset("launch", "task", "--stage", "freq", "--bundle", calc,
               "--mode", "direct", "--foreground", "--yes")
    assert r.exit_code == 1, r.output
    result = run / name
    out = calc.parent / "mode1.xyz"
    sentences = []
    r = molbuilder("frameset", "from-mode", run, "--mode", "1",
                   "--temperature", "300", "--out", out)
    assert r.exit_code == 1, r.output
    sentences.append(_said(r))
    # THE PAGE SENDS THE RESULT IT SHOWS, whose folder is its run's.
    got = served().post("/api/spectra/frameset", json={
        "path": str(result), "mode": 1, "temperature_k": 300,
        "out": str(out)})
    assert got.status_code == 400, got.get_json()
    sentences.append(got.get_json()["error"])
    r = jobset("export", "--format", "netcdf", "--to", tmp_path / "out",
               "--bundle", calc)
    assert r.exit_code == 1, r.output
    sentences.append(_said(r))
    for said in sentences:
        assert said.count(result.name) == 1, said
        for w in ("written by molbuilder 2.13.0", "before version 9",
                  "run the vibration again"):
            assert w in said, (w, said)


def test_the_bench_summary_says_a_plan_of_another_version_in_its_readers_words(
        tmp_path, monkeypatch):
    """§ 6.1, the web server's edge: the bench summary
    (`/api/bench/summary`) of a plan of another schema answers a 400 in its
    reader's words, no Python class name before them.  The route's
    catch-all re-raises a refused file to the edge; were it caught there,
    its own 400 would carry the same words behind its prefix, so this row
    holds the words and not the re-raise -- and Task setup's prep, whose
    catch-all re-raises too, meets every setup file in the calculation's
    door or as prep's own refusal first: no file on the road reaches that
    one.  THE SILENT FAILURE: *ValueError:* printed to a person (2.86.0)."""
    calc = described(road_tree(tmp_path, monkeypatch))
    declare_bench(calc, {"mpi_np": [2], "omp_threads": [1]})
    r = jobset("prep", "bench", "coarse", "--bundle", calc, "--target",
               "this")
    assert r.exit_code == 0, r.output
    plan = calc / "01_coarse" / "bench" / "job-set.json"
    _set_schema(plan, "molbuilder/bench-result@1")
    got = served().get("/api/bench/summary", query_string={"path": plan})
    body = got.get_json()
    assert got.status_code == 400, body
    said = body["error"]
    for name in ("Error:", "ValueError", "SchemaMismatch",
                 "RecordUnreadable"):
        assert name not in said, (name, said)
    for w in ("it says 'molbuilder/bench-result@1'",
              "a file of another schema"):
        assert w in said, (w, said)


def test_a_run_deck_whose_record_block_does_not_read_is_refused_at_the_web_servers_edge(
        tmp_path, monkeypatch):
    """§ 6.1, the web server's edge, and `job-contracts.md` § 3.1: a run's
    deck whose ATOM-METADATA block does not read -- its END fence cut, as a
    hand edit leaves it -- is refused where the run is opened, `POST
    /api/watch/load` of the run's folder, as a 400 in the deck's reader's
    words: the deck named, the block, the way back.  The edge's one handler
    says it (`web/app.py`), the deck's own handler folded into it.  THE
    SILENT FAILURE: a server error where the person was owed the deck's
    words."""
    from molbuilder.deck_record import BLOCK_ATOM_METADATA, fence
    from molbuilder.runs import run_of
    calc = described(road_tree(tmp_path, monkeypatch))
    prep_groups(calc, 1)
    run = calc / "01_coarse" / "run-0"
    deck = run_of(run).deck
    lines = deck.read_text().splitlines()
    kept = [ln for ln in lines if fence(ln) != (BLOCK_ATOM_METADATA, "END")]
    assert len(kept) == len(lines) - 1, deck
    deck.write_text("\n".join(kept) + "\n")
    got = served().post("/api/watch/load", json={"path": str(run)})
    body = got.get_json()
    assert got.status_code == 400, body
    for w in (deck.name, BLOCK_ATOM_METADATA, "no BEGIN/END pair",
              "checkpoint restore"):
        assert w in body["error"], (w, body)


def test_the_results_tab_says_a_transport_description_that_does_not_read_in_its_words(
        tmp_path, monkeypatch):
    """`model/parse.md` § 6: the Results tab's reader of a transport
    calculation's description refuses one that does not read -- a file of
    another schema -- in the description's reader's words, with no Python
    class name before them.  THE SILENT FAILURE: *ValueError: …* printed to
    a person (2.86.0)."""
    from molbuilder.persist import FileRefused
    from molbuilder.task_reader import TransportTaskFileParser
    from support.junction import bridged_chain
    junction = {**bridged_chain(), "info": {"calculation": {"contract": {}}}}
    tree = road_tree(tmp_path, monkeypatch, structure=junction)
    transport = described(tree, calculation="transport", name="T")
    _set_schema(transport / "task.json", "molbuilder/job-request@1")
    with pytest.raises(FileRefused) as refused:
        TransportTaskFileParser.parse(transport / "task.json")
    said = str(refused.value)
    assert "ValueError" not in said and "SchemaMismatch" not in said, said
    for w in ("it says 'molbuilder/job-request@1'",
              "a file of another schema"):
        assert w in said, (w, said)
