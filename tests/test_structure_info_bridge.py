"""The metadata bridge — a run's ``info`` store, end to end.

`archive/2026-09-01-structure-info-plan.md` § 5, settled 2026-08-30.  ``info`` is a
structure's free store (`web/molview.md` § 8.4a): a dict of key -> value
that DESCRIBES a structure without being part of it.  § 8.4a states it
"rides ``installMolecule`` in and ``exportFile`` out"; this file pins two
links of the chain that makes that true:

  1. **The composer** — ``parse.dirs.run_info.run_info``: one
     answer to *what does this run directory say about itself*, so the
     two doors that ask cannot come to disagree.
  4. **The browser** — a saved structure's store, read by the server from
     its sidecar, arrives inside the structure the viewer holds; the
     viewer's export carries it out; a structure put back keeps it.

WHY LINK 4 IS PINNED BY RUNNING IT.  The read on the way in asked for a
FLAT ``payload.info``, which no route has ever sent, so every structure
arrived with an empty store at HTTP 200 — and a pin asserting the string
``payload.info`` appeared in the file was satisfied by the broken line.
So it runs on the app's own routes: a pair opened by its path, as a tab
opens one, and what the server answered is what the viewer must hold.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from support import molview_page
from support.road import saved_by_name


# --------------------------------------------------------------------- #
#  1. The composer -- one answer to "what does this directory say"       #
# --------------------------------------------------------------------- #

class TestTheComposer:


    def test_nothing_to_say_is_none_not_an_empty_dict(self, tmp_path):
        """``None`` when the run says nothing: absent when there is nothing
        to say.  An empty dict would be a store the viewer then holds."""
        from molbuilder.parse.dirs.run_info import run_info
        assert run_info(named=str) is None
        assert run_info(named=str, deck=tmp_path / "absent.fdf") is None


def test_the_run_door_names_a_records_deck_by_its_place_in_the_tree(
        tmp_path, monkeypatch):
    """`model/parse.md` § 5b (the user, 2026-12-09: "the consistency between
    the continuation etc should be visible"): the shipped CO2 vibration run,
    placed in a projects tree as a person's calculation and read through the
    run door -- the level of theory its force-constant call ran with names
    that call's deck by its place in the tree, and says so in its own words,
    the words MolView's Metadata page shows.  THE SILENT FAILURE: a record
    naming a bare file, the run it came from said nowhere."""
    import shutil
    from molbuilder import data_dir
    from molbuilder.projects import address
    from molbuilder.runs import run_of, view_of
    from support.road import road_tree
    tree = road_tree(tmp_path, monkeypatch)
    calc = tree / "P" / "spectrum" / "CO2"
    shutil.copytree(Path(data_dir()) / "examples" / "vibration-frames-run"
                    / "CO2", calc)
    run = run_of(calc / "01_freq" / "run-0" / "fc")
    record = (view_of(run).info or {}).get("calculation") or {}
    deck = address(run.deck)
    assert deck.startswith("P/spectrum/CO2/01_freq/run-0/fc/"), deck
    assert record.get("source") == deck, record
    assert record.get("said") == (
        f"The level of theory SIESTA ran with, as {deck} states it."), record


def test_a_runs_structure_starts_with_the_records_the_structure_it_ran_on_carried(
        tmp_path, monkeypatch):
    """`model/structure.md` § 2.2a: a structure saved from a run carries that
    run's record; a calculation
    described on it, and its run's structure holds that record in its record
    history, *left when it entered* the run, beside the run's own -- and a
    third calculation on the pair the second left carries the first's entry
    on, then the second's.  The road: three calculations, each described on
    the pair its predecessor's run left (`support.road.carried_into_runs`).
    THE SILENT FAILURE: a run's structure holding its own record alone, how
    the geometry was made gone from every pair saved from it."""
    from molbuilder.projects import address
    from support.road import carried_into_runs, road_tree
    tree = road_tree(tmp_path, monkeypatch)
    (_, _, first, _), (_, run2, second, _), (_, run3, third, _) = (
        carried_into_runs(tree, runs=3))
    entered = lambda run, record: {
        "record": "calculation", "value": record,
        "why": f"left when it entered {address(run.folder)}", "left_at": None}
    assert second.info.get("record_history") == [
        entered(run2, first.info["calculation"])], second.info.get(
            "record_history")
    assert second.info["calculation"]["source"] != first.info["calculation"][
        "source"], "the run's own record is the first run's"
    assert third.info.get("record_history") == [
        entered(run2, first.info["calculation"]),
        entered(run3, second.info["calculation"])], third.info.get(
            "record_history")


def test_a_run_launched_again_from_a_run_of_points_starts_with_what_it_started_from(
        tmp_path, monkeypatch):
    """`model/structure.md` § 2.2a: a run that continued from a run of points
    -- a vibration launched again warm, its run folder's record naming the
    run of points before -- starts with what that run started from: the pair
    the calculation is of, its records *left when it entered* this run at its
    launch.  The road: CO2 described and prepped, the structure its run's view
    gives written as the shipped CO2 vibration's own pair, that run of points
    launched (its record by the launch record's one writer), then launched
    again from it.  THE SILENT FAILURE: every call of the run launched again
    holding no record of how its geometry was made."""
    import shutil
    from molbuilder.projects import address
    from molbuilder.runrecord import RunRef, write_launch
    from molbuilder.runs import run_of, view_of
    from molbuilder.workingcopy_structure import StructureCodec
    from support.real_runs import carried
    from support.road import carried_into_runs, road_tree
    co2 = {"elements": ["C", "O", "O"],
           "positions": [[5.0, 5.0, 5.0], [5.0, 5.0, 6.16], [5.0, 5.0, 3.84]],
           "cell": [10.0, 10.0, 10.0]}
    tree = road_tree(tmp_path, monkeypatch, structure=co2)
    (_, _, came_out, _), = carried_into_runs(tree, runs=1, row=co2, name="CO2")
    calc = carried(tree, "CO2")
    StructureCodec().write(came_out, calc / "CO2.source.xyz")
    first = calc / "01_freq" / "run-0"
    write_launch(first, mode="here", command=["bash", "run.sh"],
                 launched_at="2026-12-11T02:52:00Z")
    again = calc / "01_freq" / "run-1"
    shutil.copytree(first, again)
    write_launch(again, mode="here", command=["bash", "run.sh"],
                 continued_from=RunRef.read("01_freq/run-0"),
                 launched_at="2026-12-12T09:00:00Z")
    fc = run_of(again / "fc" / "CO2_01_freq.fdf")
    assert (view_of(fc).info or {}).get("record_history") == [{
        "record": "calculation", "value": came_out.info["calculation"],
        "why": f"left when it entered {address(fc.folder)}",
        "left_at": "2026-12-12T09:00:00Z"}]


def test_a_transport_runs_structure_starts_with_what_its_junction_carried(
        tmp_path, monkeypatch):
    """`model/structure.md` § 2.2a: a transport calculation cites its junction,
    and its runs start from the junction its prep composed -- which carries
    what the cited pair carried -- so a run's structure holds the cited pair's
    run record, *left when it entered* the run.  The road: the bridged chain
    described as an optimization and prepped, the structure its run's view
    gives saved, a transport calculation described citing that pair and its
    first group prepped.  THE SILENT FAILURE: the junction's relaxation and
    level of theory nowhere on a transport run's structure."""
    from molbuilder.projects import address
    from molbuilder.runs import run_of, view_of
    from support.junction import bridged_chain
    from support.road import carried_into_runs, described, prep_groups, road_tree
    tree = road_tree(tmp_path, monkeypatch, structure=bridged_chain())
    (_, _, came_out, at), = carried_into_runs(tree, runs=1, row=bridged_chain(),
                                              name="J")
    calc = described(tree, calculation="transport", name="T",
                     structure=str(at.relative_to(tree)))
    prep_groups(calc, 1)
    deck = sorted(p for p in calc.rglob("*.fdf") if "run-0" in p.parts)[0]
    run = run_of(deck)
    assert (view_of(run).info or {}).get("record_history") == [{
        "record": "calculation", "value": came_out.info["calculation"],
        "why": f"left when it entered {address(run.folder)}",
        "left_at": None}]


def test_a_vibration_deck_leaves_the_record_history_behind(tmp_path, monkeypatch):
    """`model/structure.md` § 2.2a, `engines/vibration.md` § 6.10: a deck
    carries its structure's notes but never its run records, present or past
    -- the one filter both engines' decks apply leaves the record history out
    with them, and a structure opened from the run holds it, written again by
    the run's view.  The road: two calculations, each on the pair the one
    before's run left (`support.road.carried_into_runs`), then a SIESTA
    vibration described on the second pair and prepped: its deck's
    `vibration` block holds neither.  THE SILENT FAILURE: a vibration result
    carrying its input's history as if it were its own."""
    from molbuilder.deck_record import extract_vibration_record
    from support.road import carried_into_runs, described, prep_groups, road_tree
    tree = road_tree(tmp_path, monkeypatch)
    _, (_, _, came_out, at) = carried_into_runs(tree, runs=2)
    assert came_out.info.get("record_history"), "the pair carries a history"
    calc = described(tree, name="V", calculation="vibration",
                     structure=str(at.relative_to(tree)))
    prep_groups(calc, 1)
    blocks = [b for b in (extract_vibration_record(d.read_text())
                          for d in sorted(calc.rglob("*.fdf"))
                          if "run-0" in d.parts) if b is not None]
    assert blocks, "the vibration's decks hold no vibration block"
    for block in blocks:
        info = block.get("info") or {}
        assert "record_history" not in info and "calculation" not in info, info


# --------------------------------------------------------------------- #
#  4. The browser -- the store rides in, and out                         #
# --------------------------------------------------------------------- #

#: What a person's script wrote into the store (`Structure.set_info`, the
#: Python half of the host's `data.info.set`): one entry of its own.
NOTE = ("note", {"drawn": "by hand", "relaxed": False})


@pytest.fixture(scope="module")
def pairs(isolated_projects_root_module):
    """The road's H2 saved as the road saves a structure
    (`support.road.saved_by_name`), twice: once with :data:`NOTE` in its
    store -- the sidecar carries it -- and once never described."""
    from support.road import H2, road_structure
    described = road_structure(H2)
    described.set_info(*NOTE)
    return saved_by_name(isolated_projects_root_module, {
        "described": described, "never described": H2})


def _run(app_at, pairs, snippet: str, **given):
    """The test's script on MolView's page (`support.molview_page`);
    ``given`` -- values worked out here, as constants of the same names."""
    return molview_page.run(app_at, pairs, snippet, given=given)


class TestTheBrowserSide:
    """Link 4, RUN on the app's own routes: a pair opened as a tab opens one,
    the viewer's own export, and a structure put back as a tab puts one."""

    @pytest.mark.parametrize("which", ["described", "never described"])
    def test_the_store_rides_in_with_the_file_and_out_with_its_export(
            self, app_at, pairs, which):
        """§ 8.4a: "It rides `installMolecule` in and `exportFile` out, so
        what the pane shows is exactly what the `.xyz + .molstruct.json`
        pair will carry".  A saved structure's store is its sidecar's, read
        by the server; the viewer holds what the server answered -- inside
        the structure, its one place -- and its export carries it out.  A
        store never written is not written out either: an export of it
        claims no description, not an empty one.

        MUTATION THIS MUST FAIL AGAINST: the store read beside the structure
        (a flat ``payload.info``, which no route sends) -- the ORIGINAL BUG.
        """
        out = _run(app_at, pairs, """
        const m = await loaded(WHICH);
        const file = m.exportFile();
        console.log(JSON.stringify({
            held: m.getStructure().info,
            exported: "info" in file.structure ? file.structure.info : "absent",
        }));""", WHICH=which)
        if which == "described":
            assert out["held"] == dict([NOTE]), (
                "the viewer must hold the store the server read from the "
                f"sidecar: {out['held']}")
            assert out["exported"] == dict([NOTE]), (
                "an exported pair would lose what the Metadata pane shows")
        else:
            assert out["held"] == {}, out["held"]
            assert out["exported"] == "absent", (
                "an empty store must be ABSENT from the export, not written "
                "as {}")

    def test_a_structure_put_back_keeps_its_store(self, app_at, pairs):
        """`requestBodyFor`: a structure put back is "`exportFile`'s exact
        inverse" -- what a tab puts back, as the structure card puts back
        its draft -- so its store comes back with it.  (That the envelope
        goes over alone is `test_molview_model`'s.)"""
        out = _run(app_at, pairs, """
        const shown = await loaded("described");
        const file = shown.exportFile();
        const back = createModel({});
        await back.installMolecule({ structure: file.structure });
        console.log(JSON.stringify({ held: back.getStructure().info }));""")
        assert out["held"] == dict([NOTE]), (
            f"a structure put back lost its store: {out['held']}")
