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
