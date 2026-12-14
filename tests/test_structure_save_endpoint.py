"""Round-trip contract for ``/api/structure/save`` -- the FILE-ONLY save door.

REGRESSION (task #75, the save->reload breaker): the browser used to write the
``.molstruct.json`` sidecar itself -- a blob with NO ``schema_version`` and an EMPTY
``structure_hash`` -- which the strict file-only load door (``StructureCodec.load`` ->
the sidecar's reader) then REJECTED, so every save produced a pair the app could no
longer open.  The fix routes the save through the SERVER, which reconstructs the Structure
from the wire envelope (``_shared.struct_from_body``) and writes the pair via
``StructureCodec.write`` -- Python owns the pairing AND stamps the sidecar schema.

These tests pin:
  1. what the browser hands the save door -- the STRUCTURE -- lands on disk
     as a VALID pair the load door reads back without error, with
     the metadata (frozen / regions / an assigned origin) preserved --
     ``test_a_saved_browser_payload_reads_back_whole``;
  2. the overwrite gate (409 -> needsOverwrite);
  3. path-traversal + bad-input guards return 400, never 500.
"""
from __future__ import annotations

import json

import pytest
from molbuilder.structure import FROZEN_LABEL


@pytest.fixture
def web(isolated_projects_root):
    from molbuilder.projects import populate_project_skeleton
    from molbuilder.web.app import create_app

    # The test's own projects tree, the one door pointed at it; a structure
    # saved where a person saves one -- a project's structure topic, the
    # project made as New project makes it.
    populate_project_skeleton(isolated_projects_root / "proj",
                              project_name="proj")
    client = create_app(config={}).test_client()
    client._root = isolated_projects_root / "proj" / "structure"
    return client


def _browser_blob():
    """Exactly what MolView's ``exportFile`` hands over (molview.md § 11.7): the
    STRUCTURE, not bytes. The browser assembles no coordinate document -- the
    server writes both files from this, through the one paired-file writer."""
    return {
        "elements":  ["C", "S"],
        "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        "metadata": {
            "regions":     {"anchor": [0], "frozen_atoms": [1]},
            "cell":          [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
            # An origin the person assigned at (-3, -4, -5), stored as -P
            # (structure-periodicity.md § 6.0, *A stated offset*).
            "engine_offset": [3.0, 4.0, 5.0],
        },
    }


def test_a_saved_browser_payload_reads_back_whole(web):
    """Pin 1 of this file: what the browser hands the save door lands as a pair
    the load door reads back WHOLE -- labels, the frozen set and the origin the
    person assigned -- and the retired corner is never written (plan § 5q.8,
    D2: "make sure no old retired key is written again")."""
    import numpy as np
    from molbuilder.workingcopy_structure import StructureCodec
    path = web._root / "whole.xyz"
    r = web.post("/api/structure/save",
                 json={"path": str(path), "structure": _browser_blob()})
    assert r.status_code == 200 and r.get_json()["ok"], r.get_json()
    side = json.loads(path.with_suffix(".molstruct.json").read_text())
    assert "cell_origin" not in side
    back = StructureCodec().load(path)
    assert back.label(FROZEN_LABEL) == [1] and back.label("anchor") == [0]
    assert np.allclose(back.engine_offset, [3.0, 4.0, 5.0])
    assert back.to_wire()["resolved_box"]["box_corner"] == [-3.0, -4.0, -5.0]


def test_overwrite_gate_drives_the_dialog(web):
    blob = _browser_blob()
    path = str(web._root / "x.xyz")
    assert web.post("/api/structure/save", json={"path": path, "structure": blob}).get_json()["ok"]

    # A second save WITHOUT overwrite -> 409 + needsOverwrite (the tab's
    # confirm dialog), and the pair on disk as it was.
    from pathlib import Path
    pair = (Path(path), Path(path).with_suffix(".molstruct.json"))
    kept = [f.read_bytes() for f in pair]
    r2 = web.post("/api/structure/save", json={"path": path, "structure": blob})
    assert r2.status_code == 409
    assert r2.get_json().get("needsOverwrite") is True
    assert [f.read_bytes() for f in pair] == kept

    # WITH overwrite -> ok.
    r3 = web.post("/api/structure/save",
                  json={"path": path, "structure": blob, "overwrite": True})
    assert r3.status_code == 200 and r3.get_json()["ok"] is True


def test_a_save_asks_before_it_replaces_a_lone_sidecar(web):
    """`web/projects.md` § 3, the one overwrite question, and § 4.1: a
    structure and its sidecar are one -- *"A destination whose sidecar
    already exists is refused up front rather than overwritten."*  A folder
    holding `y.molstruct.json` with no `y.xyz` beside it -- the person's
    labels, its geometry deleted by hand -- is asked about before a save of
    `y` replaces it, the question naming that file; the file stays as it
    was until a yes.

    THE SILENT FAILURE (found 2026-11-15): the check asked about the `.xyz`
    alone, so a save replaced the lone sidecar -- the person's labels --
    without a word."""
    blob = _browser_blob()
    path = web._root / "y.xyz"
    assert web.post("/api/structure/save",
                    json={"path": str(path), "structure": blob}).get_json()["ok"]
    sidecar = path.with_suffix(".molstruct.json")
    path.unlink()
    kept = sidecar.read_bytes()
    r = web.post("/api/structure/save",
                 json={"path": str(path), "structure": blob})
    assert r.status_code == 409, r.get_json()
    assert r.get_json()["replaces"] == [sidecar.name], r.get_json()
    assert sidecar.read_bytes() == kept and not path.exists()
    r = web.post("/api/structure/save",
                 json={"path": str(path), "structure": blob, "overwrite": True})
    assert r.status_code == 200 and r.get_json()["ok"], r.get_json()


def test_bad_inputs_are_400_not_500(web):
    # missing path / missing blob.
    assert web.post("/api/structure/save",
                    json={"structure": _browser_blob()}).status_code == 400
    assert web.post("/api/structure/save",
                    json={"path": "proj/y.xyz"}).status_code == 400
    # path traversal is refused by _resolve_within_roots (400, not a write).
    rt = web.post("/api/structure/save",
                  json={"path": "../secret.xyz", "structure": _browser_blob()})
    assert rt.status_code == 400


# --------------------------------------------------------------------- #
#  A range of frames -- one read, both destinations                      #
# --------------------------------------------------------------------- #

_ENV = {
    "elements": ["Au", "Au"],
    "positions": [[0, 0, 0], [2, 2, 0]],
    "metadata": {"regions": {"bridge": [0]},
                 "cell": [[8, 0, 0], [0, 8, 0], [0, 0, 8]],
                 "engine_offset": None, "axis_kind": None, "vacuum": None},
}
_FRAMES = [[[0, 0, 0], [2, 2, 0]],
           [[1, 0, 0], [3, 2, 0]],
           [[2, 0, 0], [4, 2, 0]]]
# A frame set's envelope: `frames` in place of `positions` (`model/structure.md`
# § 2.1).
_SET = {**{k: v for k, v in _ENV.items() if k != "positions"},
        "frames": _FRAMES}


def test_saving_a_range_and_downloading_it_produce_identical_bytes(web):
    """molview.md § 11.3: "Save-to-project and Download produce identical bytes."

    That is a claim about CONSTRUCTION, not a promise two code paths keep: both
    go through ``StructureCodec.pair``, so the only way they could differ is if
    one of them stopped doing so. This checks the bytes rather than the wiring.

    § 11.3 also fixes what a range produces: one extended-XYZ document with a
    block per frame, and **one** sidecar -- the labels and the cell are the
    structure's shared identity, so writing them per frame would be N chances to
    disagree.
    """
    path = str(web._root / "run.xyz")
    downloaded = web.post("/api/structure/export",
                          json={"structure": _SET, "name": "run"}).get_json()
    saved = web.post("/api/structure/save",
                     json={"structure": _SET, "path": path}).get_json()
    assert saved["ok"] is True, saved

    on_disk = (web._root / "run.xyz").read_text(encoding="utf-8")
    handed = {f["name"]: f["text"] for f in downloaded["files"]}
    assert on_disk == handed["run.xyz"], (
        "the project save and the download produced different bytes")
    assert on_disk.splitlines().count("2") == 3, "one block per frame"
    assert "Lattice=" not in on_disk, (
        "the cell has one home, the sidecar -- the comment line is never "
        "metadata (model/structure.md § 2.3)")
    assert downloaded["frames"] == 3

    # WHAT THE SAVE WROTE: the topic's README was made with the project.
    written = sorted(p.name for p in web._root.iterdir()
                     if p.name != "README.md")
    assert written == ["run.molstruct.json", "run.xyz"], (
        f"a range must write ONE sidecar beside the one document: {written}")
    # The NAMES agree too, not just the bytes -- given the same stem, the two
    # destinations produce the same pair of filenames.
    assert sorted(handed) == written, (
        f"the download and the save named the pair differently: "
        f"{sorted(handed)} vs {written}")
    # The SIDECAR compared as content, not as text: `created_at` is provenance
    # stamped per call, so two separate requests differ there by construction
    # and a text comparison only passed while both landed in the same second.
    saved_side = json.loads((web._root / "run.molstruct.json").read_text())
    handed_side = json.loads(handed["run.molstruct.json"])
    assert {k: v for k, v in handed_side.items() if k != "created_at"} == \
           {k: v for k, v in saved_side.items() if k != "created_at"}, (
        "the download and the save produced different sidecar content")
    assert json.loads((web._root / "run.molstruct.json").read_text()
                      )["regions"] == {"bridge": [0]}


def test_one_frame_is_the_request_it_always_was(web):
    """One frame writes the plain `.xyz` every code reads; the format follows
    the frames the structure holds (`model/structure.md` § 2.4)."""
    path = str(web._root / "one.xyz")
    assert web.post("/api/structure/save",
                    json={"structure": _ENV, "path": path}).get_json()["ok"]
    text = (web._root / "one.xyz").read_text(encoding="utf-8")
    assert text.count("Lattice=") == 0, "a single frame stays a plain .xyz"
    assert text.splitlines()[0].strip() == "2"


def test_the_gate_judges_a_save_exactly_as_an_export(web):
    """2026-08-20: a save and a download cannot produce different bytes — and
    they must not disagree about a refusal either.  Until this landed,
    ``/api/structure/save`` wrote a cell that ``/api/structure/export``
    refuses, without a word -- here a flat one, a box with no volume."""
    client, tmp_path = web, web._root
    body = {
        "structure": {
            "elements": ["O"],
            "positions": [[0.0, 0.0, 0.0]],
            "metadata": {
                "cell": [[3, 0, 0], [0, 3, 0], [0, 0, 0]],    # no volume
                "axis_kind": ["periodic", "periodic", "periodic"],
            },
        },
    }
    exp = client.post("/api/structure/export",
                      json=dict(body, name="bad"))
    sav = client.post("/api/structure/save",
                      json=dict(body, path=str(tmp_path / "bad.xyz")))
    assert exp.status_code == 400 and sav.status_code == 400
    assert exp.get_json()["error"] == sav.get_json()["error"]
    assert not (tmp_path / "bad.xyz").exists(), "the refused save wrote"


def test_a_saves_notices_match_an_exports_for_the_same_structure(web):
    """The verdicts ride BOTH doors' responses, and they are the same
    verdicts — one gate, two doors (2026-08-20)."""
    client, tmp_path = web, web._root
    body = {
        "structure": {
            "elements": ["O"],
            "positions": [[1.0, 1.0, 1.0]],
            "metadata": {
                # A box the atom sits OUTSIDE of (spans 4..12 per axis) under
                # an origin the person assigned at (4, 4, 4): legal, kept, and
                # WARNED about (`cell.atoms_outside`, § 6.0 -- the edit stands)
                # -- so the doors have a verdict to disagree over if one of
                # them stops asking the gate.
                "cell": [[8, 0, 0], [0, 8, 0], [0, 0, 8]],
                "engine_offset": [-4.0, -4.0, -4.0],
                "axis_kind": ["isolated", "isolated", "isolated"],
            },
        },
    }
    exp = client.post("/api/structure/export",
                      json=dict(body, name="warned")).get_json()
    sav = client.post("/api/structure/save",
                      json=dict(body,
                                path=str(tmp_path / "warned.xyz"))).get_json()
    assert exp["ok"] and sav["ok"], (exp, sav)
    assert any(n["where"] == "cell.atoms_outside" for n in exp["notices"]), \
        "precondition: the gate must have something to say"
    assert sav["notices"] == exp["notices"]


def test_a_save_names_the_run_records_the_pair_carries(tmp_path, monkeypatch):
    """`web/tabs.md` § 6, `model/structure.md` § 2.2a (the user, 2026-12-09:
    "the user should be notified"): a structure carrying its run's record and
    the record its input carried into the run (its record history), the
    record then outdated by an edit, is saved -- and the save names the
    record the pair carries, says it is outdated, and how many earlier
    records its history holds; the export of the same structure says the
    same.  The same pair with its run's record removed by hand still says its
    history.  The road: two calculations, the second described on the pair
    the first's run left (`support.road.carried_into_runs`), the structure
    the second's run gives moved by the translate a person presses.  THE
    SILENT FAILURE: a pair written with records nobody sees until the
    Metadata page is opened."""
    from molbuilder.modify import translate
    from molbuilder.web.app import create_app
    from support.road import carried_into_runs, road_tree
    tree = road_tree(tmp_path, monkeypatch)
    _, (_, _, came_out, _) = carried_into_runs(tree, runs=2)
    moved = translate(came_out, [0.1, 0.0, 0.0])
    client = create_app(config={}).test_client()

    def saved(struct, stem):
        body = {"structure": struct.to_dict()}
        sav = client.post("/api/structure/save", json=dict(
            body, path=str(tree / "P" / "structure" / f"{stem}.xyz"))).get_json()
        exp = client.post("/api/structure/export",
                          json=dict(body, name=stem)).get_json()
        assert sav["ok"] and exp["ok"], (sav, exp)
        assert sav["notices"] == exp["notices"]
        said = [n["message"] for n in sav["notices"]
                if n["where"] == "structure.records"]
        assert len(said) == 1, sav["notices"]
        return said[0]

    said = saved(moved, "carried")
    assert (moved.info["calculation"]["source"] in said and "outdated" in said
            and "1 earlier record" in said), said
    history_only = moved.copy()
    history_only.apply_info_dict(
        {"record_history": moved.info["record_history"]})
    said = saved(history_only, "history-only")
    assert "1 earlier record" in said, said
