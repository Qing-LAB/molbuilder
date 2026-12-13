"""A described calculation is read through one door (`architecture.md`
§ 3.2, rule A16): `calculation.open` answers the folder states a verb
meets, and each record's own door answers ``None`` for a record that is
not there -- never a probe of a path at a call site.

Silent failure otherwise: nine call sites once wrote out "read the
description, find and read the template, load the plan if there", each
wrapping the refusal its own way (2026-10-19).  The
calculation is described through the designed road (`molbuilder describe`,
`tests/support/road.py`), never hand-built."""
from __future__ import annotations

import pytest

from molbuilder import calcdirs
from molbuilder import calculation as C
from molbuilder import task as T
from molbuilder import template_file as TP
from molbuilder.jobset.model import JobSet
from support.road import described, road_tree


def test_a_described_calculation_opens_once_with_its_records(
        tmp_path, monkeypatch):
    from molbuilder import job_request as JR
    bundle = described(road_tree(tmp_path, monkeypatch))
    calc = C.open(bundle)
    assert calc.base == bundle.resolve()
    assert calc.label == calc.task.label
    assert calc.request == JR.of(bundle, calc.task)
    assert calc.template.path == TP.template_path(bundle, calc.label)
    assert calc.template_text == calc.template.path.read_text(encoding="utf-8")
    assert calc.jobset is None, "no prep has written a plan yet"


@pytest.mark.parametrize("state, words, way", [
    # (what the folder holds, what the refusal says, the way out it names)
    ("empty", "is not a described calculation", "molbuilder describe"),
    ("no template", "no template beside it", "molbuilder describe"),
    # `execution/job-request.md` § 7: the two records are written together
    ("no job request", "no job-request.json beside it", "Task setup's Save"),
])
def test_a_folder_that_is_not_a_calculation_is_refused_as_one_thing(
        tmp_path, monkeypatch, state, words, way):
    """`execution/job-contracts.md` § 6.1b: an acting verb opens a
    calculation with every record it acts on -- a folder holding none, or
    a description without its template or job request, is refused as one
    thing, its way out named; a door that reads opens a description
    whatever its template and job request, the one missing said, its record
    ``None``.  THE SILENT FAILURE: a calculation's results unreadable for a
    record the reading never asks (2.101.0 to 2.107.0)."""
    from molbuilder import job_request as JR
    from molbuilder import persist
    bundle = described(road_tree(tmp_path, monkeypatch))
    folder = bundle
    if state == "empty":
        folder = tmp_path / "bare"
        folder.mkdir()
    elif state == "no template":
        TP.template_path(bundle, T.of(bundle).label).unlink()
    else:
        JR.path_of(bundle).unlink()
    if state != "empty":
        with pytest.warns(UserWarning) as said:
            calc = C.open(folder)
        said = [str(w.message) for w in said]
        gone = "template" if state == "no template" else "request"
        assert getattr(calc, gone) is None, calc
        missing = {"template": "H2.template.toml",
                   "request": "job-request.json"}[gone]
        assert any(missing in n for n in calc.unread), calc.unread
        assert all(u in said for u in calc.unread), (calc.unread, said)
    with persist.acting("prep"), pytest.raises(C.NotACalculation) as err:
        C.open(folder)
    assert words in str(err.value), str(err.value)
    assert way in str(err.value), str(err.value)


@pytest.mark.parametrize("record", ["task.json", "job-request.json"])
@pytest.mark.parametrize("ending, encoding, says", [
    (",}", "utf-8", "invalid JSON"),
    (', "note": "café"}', "cp1252", "save it as UTF-8"),
], ids=["a slip of the hand", "an editor that does not save UTF-8"])
def test_a_record_a_person_broke_is_refused_naming_it(
        tmp_path, monkeypatch, record, ending, encoding, says):
    """`execution/job-request.md` § 7: *"A person may edit either file; a
    reader refuses what does not read, naming the file."*  An acting verb
    refuses the calculation for it; a door that reads opens it on its
    description, the job request's words said (`execution/job-contracts.md`
    § 6.1b) -- a description that does not read is no calculation to open.
    THE SILENT FAILURE: a slip of the hand in one of them answered as
    `Expecting value: line 1 column 12`, with no word of which file to
    open; a file an editor saved in its own code page was called *not
    JSON*, sending the person to look for a comma, with no word of the way
    out."""
    from molbuilder import persist
    bundle = described(road_tree(tmp_path, monkeypatch))
    broken = bundle / record
    kept = broken.read_text(encoding="utf-8").rstrip().rstrip("}")
    broken.write_bytes((kept + ending).encode(encoding))
    if record == "job-request.json":
        with pytest.warns(UserWarning):
            calc = C.open(bundle)
        assert calc.request is None
        assert any(record in n and says in n for n in calc.unread), \
            calc.unread
    else:
        with pytest.raises(ValueError):
            C.open(bundle)
    with persist.acting("prep"), pytest.raises(ValueError) as err:
        C.open(bundle)
    assert record in str(err.value), str(err.value)
    assert says in str(err.value), str(err.value)


def test_each_records_door_answers_none_for_a_record_that_is_not_there(
        tmp_path):
    folder = tmp_path / "bare"
    folder.mkdir()
    assert T.of(folder) is None
    assert not calcdirs.described(folder)
    assert JobSet.of(folder) is None
    assert TP.of(folder, "anything") is None
