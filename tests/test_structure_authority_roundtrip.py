"""Round-trip invariant for the consolidated Structure authority
(docs/model/structure.md).

Build a Structure with EVERY metadata field set to a NON-default value
(crucially a non-zero STATED ``engine_offset``) and assert it survives each
hop of the ONE codec unchanged:

  * ``Structure.from_dict(s.to_dict())``      -- the pure Python round-trip unit
  * ``StructureCodec`` write, then read        -- the paired .xyz + .json file unit
  * ``s.to_dict()`` + ``s.to_wire()``         -- the server->client answer
                                                 carries the stated offset (the
                                                 dict's metadata) and the
                                                 box_corner the server resolved
                                                 (``resolved_box`` beside it)

Nobody outside ``Structure`` names a metadata field, so pinning it here pins it
everywhere the codec is used.
"""
import numpy as np
import pytest

from molbuilder.structure import Structure
from molbuilder.workingcopy_structure import StructureCodec


# --------------------------------------------------------------------------- #
#  Fixture -- every metadata field non-default                                #
# --------------------------------------------------------------------------- #

_META = {
    "cell":         [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
    # A STATED offset: the origin (0.5, 1.5, 2.5) a person assigned, stored as
    # -P (structure-periodicity.md § 6.0).  Still CONTAINING -- the engine gets
    # (0.5, 0.5, 0.5) and (3.5, 3.5, 3.5) in the 10 A box -- because this
    # fixture is about the pair, not about the warning an outside atom earns.
    "engine_offset": [-0.5, -1.5, -2.5],
    "axis_kind":    ["periodic", "periodic", "isolated"],
    "vacuum":       [0.0, 0.0, 2.0],
    # ONE label store: the reserved label is a member, not a field beside it.
    "regions":      {"electrode": [0], "channel": [1], "frozen_atoms": [0]},
    "annotations":  {"charge": {"kind": "value",
                                "data": {"0": 0.1, "1": -0.1}}},
}

# The canonical field set the codec must preserve intact (annotations compared
# via metadata_to_dict so channel serialisation is included).
# `regions` is the whole label store -- the reserved labels are in it, so there
# is no `frozen_atoms` field to preserve separately (molview.md § 6.6).
_METADATA_FIELDS = ("cell", "engine_offset", "axis_kind",
                    "vacuum", "regions")


def _fully_populated_structure() -> Structure:
    s = Structure(
        elements=["C", "O"],
        positions=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        title="junction-cell",
    )
    s.apply_metadata_dict(_META)
    return s


def _eq(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.allclose(np.asarray(a, float), np.asarray(b, float))
    return a == b


def _assert_metadata_preserved(got: Structure, want: Structure) -> None:
    for f in _METADATA_FIELDS:
        assert _eq(getattr(got, f), getattr(want, f)), (
            f"metadata field {f!r} drifted: "
            f"{getattr(got, f)!r} != {getattr(want, f)!r}"
        )
    # The whole metadata block (incl. annotations) must be byte-identical.
    assert got.metadata_to_dict() == want.metadata_to_dict()
    # Coordinates + identity columns survive too.
    assert np.allclose(got.positions, want.positions)
    assert list(got.elements) == list(want.elements)
    assert got.title == want.title


# --------------------------------------------------------------------------- #
#  § 5.1  Pure Python codec round-trip                                         #
# --------------------------------------------------------------------------- #

def test_to_dict_from_dict_round_trip_preserves_all_metadata():
    s = _fully_populated_structure()
    r = Structure.from_dict(s.to_dict())
    _assert_metadata_preserved(r, s)


def test_to_dict_metadata_nested_under_metadata_key():
    """The canonical dict nests the metadata block under ``metadata`` (the ONE
    home) -- so the field set is named once, not sprayed at the top level."""
    d = _fully_populated_structure().to_dict()
    assert set(_METADATA_FIELDS).issubset(d["metadata"].keys())
    # Top level carries only coords + identity columns, never a metadata field.
    assert not (set(_METADATA_FIELDS) & set(d.keys()))


# --------------------------------------------------------------------------- #
#  § 5.2  Paired .xyz + .molstruct.json file round-trip (StructureCodec --     #
#         the paired-file door)                                                #
# --------------------------------------------------------------------------- #

def test_read_write_pair_round_trip_preserves_all_metadata(tmp_path):
    s = _fully_populated_structure()
    xyz = tmp_path / "m.xyz"
    StructureCodec().write(s, xyz)
    assert (tmp_path / "m.molstruct.json").exists(), "sidecar half not written"
    r = StructureCodec().load(xyz)
    _assert_metadata_preserved(r, s)
    # ON DISK, not only after a read: the stated offset is written as stated,
    # and the retired corner never is (plan § 5q.8, D2: "make sure no old
    # retired key is written again").
    import json as _json
    side = _json.loads((tmp_path / "m.molstruct.json").read_text())
    assert "cell_origin" not in side
    assert side["engine_offset"] == [-0.5, -1.5, -2.5]


# --------------------------------------------------------------------------- #
#  § 5.3  Wire view carries the server-resolved origin                         #
# --------------------------------------------------------------------------- #

def test_to_wire_carries_the_stated_offset_and_the_box_corner():
    """The wire sends the offset AS STATED -- raw, in the structure's own
    ``metadata``, so a client echoes it back -- and where the box is drawn,
    resolved by the server in ``resolved_box``: ``box_corner`` =
    ``-engine_offset`` of these coordinates (`structure-periodicity.md` § 6.0;
    plan § 5q.3, *the browser never computes a corner*)."""
    s = _fully_populated_structure()
    meta, box = s.to_dict()["metadata"], s.to_wire()["resolved_box"]
    assert meta["engine_offset"] == [-0.5, -1.5, -2.5]
    assert box["box_corner"] == [0.5, 1.5, 2.5]
    assert "cell_origin" not in meta and "resolved_cell_origin" not in box
    assert box["resolved_cell"] == _META["cell"]
    assert meta["axis_kind"] == ["periodic", "periodic", "isolated"]
    assert meta["vacuum"] == [0.0, 0.0, 2.0]


def test_to_wire_places_a_crystal_by_the_rule_not_at_the_world_origin():
    """An explicit cell and no stated offset -- an imported crystal: the RULE
    places it, the atom centred in the cell, so the box is drawn at
    ``-engine_offset`` and not at the world origin: § 6.0 makes placement one
    rule."""
    s = Structure(elements=["C"], positions=np.array([[0.5, 0.5, 0.5]]))
    s.apply_metadata_dict({
        "cell": [[5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0]],
    })
    assert s.to_dict()["metadata"]["engine_offset"] is None
    assert np.allclose(s.to_wire()["resolved_box"]["box_corner"],
                       [-2.0, -2.0, -2.0])


def test_an_assigned_origin_survives_deleting_every_atom():
    """Delete every atom of a structure whose origin the person assigned: the
    offset stays -- an edit keeps it, and `delete_atoms` carries it -- and the
    wire still says where the box is.  Sending no corner for an empty
    structure showed it as Automatic, and the Cell page's next Apply sent that
    back, clearing an origin nobody cleared (found in review, 2026-09-25).

    Contract: `model/structure-periodicity.md` § 6.0, *A stated offset* (edits
    keep it); plan § 5q.3 (the wire)."""
    from molbuilder.modify import delete_atoms
    s = Structure(elements=["C", "O"],
                  positions=np.array([[0.0, 0, 0], [1.13, 0, 0]]),
                  cell=np.eye(3) * 8.0, axis_kind=("isolated",) * 3,
                  engine_offset=np.array([2.0, 3.0, 4.0]))
    empty = delete_atoms(s, [0, 1])
    assert empty.n_atoms == 0
    assert empty.to_dict()["metadata"]["engine_offset"] == [2.0, 3.0, 4.0]
    assert empty.to_wire()["resolved_box"]["box_corner"] == [-2.0, -3.0, -4.0]


def test_derived_structure_round_trips_with_cell_still_null(tmp_path):
    """§ 6.1 clause 1: derived-ness SURVIVES the pair round-trip — a
    resolved view must never be persisted as truth."""
    import numpy as np
    from molbuilder.structure import Structure
    from molbuilder.workingcopy_structure import StructureCodec
    s = Structure(elements=["H", "H"],
                  positions=np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]]),
                  vacuum=(3.0, 3.0, 3.0))
    codec = StructureCodec()
    codec.write(s, tmp_path / "d.xyz")
    back = codec.load(tmp_path / "d.xyz")
    assert back.cell is None and back.engine_offset is None
    assert back.vacuum == (3.0, 3.0, 3.0)


def test_save_endpoint_gates_a_corrupted_blob_without_inventing_an_origin(
        isolated_projects_root):
    """The SAVER half of the gate (§ 6.1 clause 2): a browser blob whose typed
    cell does not wrap its atoms passes the gate on its way to disk, and the
    written sidecar states NO offset -- the rule's placement is a view, never
    written as truth (2026-07-29), so the file that comes back is placed by the
    rule: the atoms centred in the 7 Å cell (`structure-periodicity.md`
    § 6.0), and the retired corner absent (D2)."""
    import json as _json
    import numpy as np
    from molbuilder.structure import Structure
    from molbuilder.workingcopy_structure import StructureCodec
    sdir = isolated_projects_root / "P" / "structure"
    sdir.mkdir(parents=True)
    s = Structure(elements=["H", "H"],
                  positions=np.array([[10.0, 10.0, 10.0],
                                      [12.0, 10.0, 10.0]]),
                  vacuum=(2.5, 2.5, 2.5))
    s.cell = np.eye(3) * 7.0          # corrupted: no origin, atoms outside
    s.__post_init__()
    # The save door takes the STRUCTURE, not a document the caller wrote
    # (molview.md § 11.7) -- `to_dict` is the shape every door speaks.
    from molbuilder.web.app import create_app
    client = create_app(config={}).test_client()
    r = client.post("/api/structure/save", json={
        "path": str(sdir / "m.xyz"), "structure": s.to_dict()})
    assert r.status_code == 200, r.get_json()
    side = _json.loads((sdir / "m.molstruct.json").read_text())
    assert "cell_origin" not in side
    assert side["engine_offset"] is None
    back = StructureCodec().load(sdir / "m.xyz")
    assert np.allclose(back.to_wire()["resolved_box"]["box_corner"],
                       [7.5, 6.5, 6.5])


@pytest.mark.parametrize("title", ["water\ncopy", "water\u2028copy",
                                   "water\r\ncopy"],
                         ids=["a newline", "Unicode's line separator",
                              "a carriage return and newline"])
def test_a_title_with_a_line_break_saves_on_one_line(title,
                                                     isolated_projects_root):
    """`model/structure.md` § 2.2c (the user, 2026-12-04: "Fold to a space,
    say so"): a title holding a line break is written on one line -- the
    saved pair reads back whole, its title "water copy" -- and the save says
    so.  THE FAILURE: on 2.96.0 the save of each of these answered 400, the
    line break splitting the file's comment line from its title."""
    import numpy as np
    from molbuilder.structure import Structure
    from molbuilder.workingcopy_structure import StructureCodec
    from molbuilder.web.app import create_app
    sdir = isolated_projects_root / "P" / "structure"
    sdir.mkdir(parents=True)
    s = Structure(elements=["O", "H", "H"],
                  positions=np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0],
                                      [-0.24, 0.93, 0.0]]), title=title)
    r = create_app(config={}).test_client().post(
        "/api/structure/save",
        json={"path": str(sdir / "w.xyz"), "structure": s.to_dict()})
    assert r.status_code == 200, r.get_json()
    said = [n["message"] for n in r.get_json()["notices"]
            if n["where"] == "structure.title_folded"]
    assert said == ["the title's line break became a space: it is written "
                    "as 'water copy'"], r.get_json()["notices"]
    back = StructureCodec().load(sdir / "w.xyz")
    assert (back.n_atoms, back.title) == (3, "water copy")


@pytest.mark.parametrize("calculation", ["optimization", "vibration"])
def test_a_title_any_words_reads_unchanged_in_the_pyscf_scripts_header(
        prepared, calculation):
    """`model/structure.md` § 2.2c: both PySCF scripts write the title inside
    their opening docstring, through one door (`pyscf.input.docstring_words`),
    so a title holding three quote marks or a backslash escape neither closes
    nor breaks it -- the script parses, and its docstring says the title as
    given.  THE FAILURE: on 2.96.0 such a title closed the docstring and prep
    refused, "the generated script does not parse".  A line break is the save
    test's, above.  The script is read through its parser."""
    import ast
    import numpy as np
    from molbuilder.structure import Structure
    title = 'my """best""" water \\N{x} again'
    s = Structure(elements=["O", "H", "H"],
                  positions=np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0],
                                      [-0.24, 0.93, 0.0]]), title=title)
    _d, _s, deck = prepared(s, "pyscf", calculation=calculation,
                            template=(dict(already_relaxed=True)
                                      if calculation == "vibration" else None))
    doc = ast.get_docstring(ast.parse(deck), clean=False)
    (line,) = [ln for ln in doc.splitlines() if ln.startswith("System")]
    assert line.split(":", 1)[1].strip() == title, line


def test_a_pdb_title_with_a_line_break_reads_back_on_one_line():
    """`model/structure.md` § 2.2c: the PDB's TITLE records carry the title
    on one line.  THE SILENT FAILURE: 2.96.0 wrote ``TITLE     water`` and a
    bare ``copy`` line, and the title read back as "water"."""
    import numpy as np
    from molbuilder.structure import Structure
    s = Structure(elements=["O", "H", "H"],
                  positions=np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0],
                                      [-0.24, 0.93, 0.0]]),
                  title="water\ncopy")
    back = Structure.from_pdb(s.to_pdb())
    assert (back.n_atoms, back.title) == (3, "water copy")


class TestAnAppendKeepsTheCanvasFacts:
    """`model/structure.md` § 2.2b.  What an edit does to the record a real run
    left on its structure: `test_an_edit_on_a_recorded_structure_e2e.py`."""

    def test_appending_to_a_derived_box_keeps_its_axes_and_its_vacuum(self):
        """A cell nobody STATED still has facts on it.

        `concat` takes the lattice from whichever input carries an
        explicit cell; when none does it took nothing at all, so a canvas
        in the derived-box regime lost its transport axis and the vacuum
        the person typed the moment anything was appended to it — and
        said nothing, because a dropped field raises no notice. § 2.2a
        lists this seam among the ones that carry everything.
        """
        import numpy as np
        from molbuilder.structure import Structure
        from molbuilder.modify import append_structure
        base = Structure(elements=["C"], positions=np.array([[0., 0, 0]]),
                         axis_kind=("isolated", "isolated", "transport"),
                         vacuum=(5.0, 5.0, 0.0))
        other = Structure(elements=["H"], positions=np.array([[3., 0, 0]]))
        out = append_structure(base, other)
        out = out[0] if isinstance(out, tuple) else out
        assert out.axis_kind == ("isolated", "isolated", "transport"), \
            "the transport axis was dropped"
        assert out.vacuum == (5.0, 5.0, 0.0), "the typed vacuum was dropped"

    def test_an_incoming_fragment_does_not_overwrite_the_canvas_facts(self):
        """The other half, and the one that bit: when the ADDITION is the
        one carrying a cell, its `axis_kind` and `vacuum` rode in with it.

        Appending a slab onto a molecule the user had given 8 Å of vacuum
        replaced that vacuum with the slab's deliberate zero and turned two
        isolated axes crystalline — silently, because afterwards nothing was
        outside the box for `cell.check` to notice.

        `model/structure.md` § 2.2b is the rule: the CELL comes from
        whoever states one, `axis_kind` / `vacuum` / `info` come from the
        canvas. The slab's box IS adopted here and that is correct — it is
        the only lattice in play. What must not ride in with it is the rest.
        """
        import numpy as np
        from molbuilder.structure import Structure
        from molbuilder.modify import append_structure
        canvas = Structure(elements=["C", "O"],
                           positions=np.array([[0., 0, 0], [1.13, 0, 0]]),
                           vacuum=(8.0, 8.0, 8.0))
        slab = Structure(elements=["Au", "Au"],
                         positions=np.array([[0., 0, 5.], [1.44, 1.44, 5.]]),
                         cell=np.diag([2.88, 2.88, 20.]),
                         axis_kind=("periodic", "periodic", "isolated"),
                         vacuum=(0.0, 0.0, 0.0),
                         engine_offset=np.array([1.0, 1.0, 5.0]))
        out, notes = append_structure(canvas, slab)
        assert out.vacuum == (8.0, 8.0, 8.0), \
            "the fragment's vacuum replaced the one the user typed"
        assert out.axis_kind == ("isolated", "isolated", "isolated"), \
            "the fragment's axis kinds replaced the canvas's"
        # § 2.2b row 1: the slab's box IS adopted onto a canvas that states
        # none.  The two asserts above pin what must NOT ride in, and this
        # pins what must.
        assert out.cell is not None, \
            "the only lattice in play was not adopted at all"
        assert np.allclose(out.cell, np.diag([2.88, 2.88, 20.])), \
            f"the adopted lattice is not the slab's: {out.cell}"
        # The slab's stated offset described its coordinates BEFORE the
        # append centred them, so it does not ride in with the cell: the box
        # centres on the joined atoms, and the append says so (plan § 5q D9).
        assert out.engine_offset is None, out.engine_offset
        assert any("stated origin was dropped" in n for n in notes), notes


class TestInfoIsANamespaceOfClusters:
    """PINS: `model/structure.md` § 2.2a — `info` is a namespace, one
    top-level key per subsystem, and nothing writes inside someone else's.

    WHY IT NEEDED A DOOR *(user, 2026-09-22)*.  The shape was already
    decided on the browser side — `molview.data.info` has offered
    `set(key, value)` / `remove(key)` since it shipped — and Python had no
    equivalent. So three callers assigned `struct.info` directly, which
    replaces the WHOLE store: any subsystem recording its own metadata
    would take the recorded calculation contract with it unless it thought
    to copy that across too.
    """

    @staticmethod
    def _clustered():
        """One cluster in the store -- any subsystem's: the door reads no
        cluster's name or what it holds, so this is no run's record."""
        s = Structure(elements=["H"], positions=np.array([[0.0, 0.0, 0.0]]))
        s.set_info("a_subsystem", {"nested": {"a_value": 400}})
        return s

    def test_one_cluster_does_not_disturb_another(self):
        """The whole point: this is what a bare `struct.info = {...}` got
        wrong."""
        s = self._clustered()
        s.set_info("provenance", {"built_by": "the slab wizard"})
        assert s.info["a_subsystem"] == {"nested": {"a_value": 400}}
        assert s.info["provenance"] == {"built_by": "the slab wizard"}

    def test_a_cluster_is_dropped_explicitly_and_alone(self):
        """§ 2.2a: a strip is explicit. `drop_info` says it for one cluster,
        `replace(info={})` for the whole store."""
        s = self._clustered()
        s.set_info("provenance", {"built_by": "x"})
        assert s.drop_info("provenance") is True
        assert sorted(s.info) == ["a_subsystem"]
        assert s.drop_info("provenance") is False, "already gone is not an error"

    def test_a_cluster_must_survive_the_sidecar(self):
        """`info` is written to `.molstruct.json`, so a value that cannot be
        JSON is refused HERE — with the caller and the bad value both in
        hand — rather than at the writer, several steps later, on a
        structure that has since been edited."""
        s = self._clustered()
        with pytest.raises(ValueError, match="JSON"):
            s.set_info("bad", {"fn": object()})
        with pytest.raises(ValueError, match="non-empty"):
            s.set_info("", {})
        assert sorted(s.info) == ["a_subsystem"], "a refusal changed nothing"

    def test_the_whole_store_door_checks_the_shape(self):
        """`apply_info_dict` is the in-place sibling of `replace(info=...)`
        and the one the three whole-store writers needed — a sidecar load, a
        caller-stated block, and the Results tab's run record each adopt an
        entire store rather than one cluster."""
        s = self._clustered()
        with pytest.raises(ValueError, match="cluster-name"):
            s.apply_info_dict(["not", "a", "dict"])

        # REPLACE, NOT MERGE -- and the fixture has TWO clusters so the two
        # can be told apart.  Every production caller happens to start from
        # an empty store (a sidecar load, a run record, a text import, a
        # `.XV` compose all build the Structure a few lines earlier), so a
        # shallow-merge bug would satisfy this test with only one cluster
        # present and leak the other forward the day a caller stopped
        # starting empty.
        s.set_info("provenance", {"built_by": "the slab wizard"})
        s.apply_info_dict({"a_subsystem": {"replaced": True}})
        assert s.info == {"a_subsystem": {"replaced": True}}, (
            "the store was merged, not replaced -- `provenance` survived a "
            "call that did not name it")

        s.apply_info_dict(None)
        assert s.info == {}, "None clears it -- 'this pair records nothing'"

    def test_the_canonical_deserialiser_is_not_a_weaker_door(self):
        """`from_dict` is `info`'s door on the way IN (§ 2.2a), and it used
        to be a laxer one: it checked the block was a dict and assigned it,
        where `set_info` / `apply_info_dict` also refuse an empty cluster
        name and JSON-round-trip the value.

        It is the door the BROWSER reaches -- `_shared.struct_from_body`
        rebuilds every edited structure through it -- so measured
        2026-09-22, `info: {"": ...}` POSTed to a modify route came back at
        HTTP 200 and would have reached the sidecar.
        """
        with pytest.raises(ValueError, match="non-empty"):
            Structure.from_dict({"elements": ["H"], "positions": [[0.0, 0, 0]],
                                 "info": {"": {"smuggled": True}}})

    # NOT TESTED HERE: that the store survives a pair round trip.
    # `test_molstruct_json.py::test_info_rides_the_pair_whole` already
    # asserts exactly that, through the same codec door, on a nested store.
    # A second copy would be a test per call site, which earns no place
    # (`process/testing.md`).


def _through_the_file_load(record, _client, _root):
    """The codec's file read, the door every builder reads through."""
    return StructureCodec().load(record).title


def _through_the_paste(record, client, _root):
    """`POST /api/build/load` with the file's text and name, as the
    Molbuilder tab's paste sends it; the title of the structure answered."""
    answer = client.post("/api/build/load", json={
        "text": record.read_text(), "filename": record.name})
    assert answer.status_code == 200, answer.get_json()
    return Structure.from_dict(answer.get_json()["structure"]).title


def _through_the_upload(record, client, root):
    """`POST /api/files/upload` of the file into a project's structure
    topic, made as a person makes one; the comment line of the file it
    wrote, by the format's reader -- what a tool reading the `.xyz` alone
    is told."""
    import io
    from molbuilder.parse.engines.xyz import read_frames
    from molbuilder.projects import populate_project_skeleton
    populate_project_skeleton(root / "P", project_name="P")
    answer = client.post(
        "/api/files/upload", content_type="multipart/form-data",
        data={"target_dir": str(root / "P" / "structure"),
              "file": (io.BytesIO(record.read_bytes()), record.name)})
    assert answer.status_code == 200, answer.get_json()
    return read_frames(answer.get_json()["path"])[0][0]


class TestTitleBelongsToTheGeometryFile:
    """`model/structure.md` § 2.2c — ONE rule, four things it decides.

    `title` is not a sidecar column.  It IS the `.xyz` comment line and the
    PDB TITLE record, and the geometry file is its only home.  Held in both
    halves instead, with no authority between them, all four assertions
    below are false.

    One test, not four: they are one rule's observable consequences on a
    file, and splitting them would pin the same fact four times
    (`process/testing.md` -- unifying must REDUCE the count).  The second
    is the rule through each door that reads a structure's text, a row a
    door.
    """

    def _pair(self, tmp_path, name, comment):
        (tmp_path / name).write_text(
            f"2\n{comment}\nC  0.000000  0.000000  0.000000\n"
            f"O  1.130000  0.000000  0.000000\n")
        return tmp_path / name

    def test_the_geometry_file_owns_the_title(self, tmp_path):
        from molbuilder.workingcopy_structure import StructureCodec
        from molbuilder.sidecars import molstruct
        codec = StructureCodec()

        # 1. THE MACHINE HALF OF AN EXTENDED-XYZ COMMENT IS NOT A NAME.
        # An ASE/VMD file gave a "title" of the header itself, which was then
        # persisted as the structure's IDENTITY beside a correct 3x3 cell.
        p = self._pair(tmp_path, "ase.xyz",
                       'Lattice="10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0" '
                       'Properties=species:S:1:pos:R:3 pbc="T T T"')
        s = codec.load(p)
        assert s.title == "", f"the extxyz header became a name: {s.title!r}"
        # ...nor metadata: the comment line is never read as a cell
        # (`model/structure.md` § 2.3).
        assert s.cell is None, "the comment line's Lattice= became the cell"

        # 2. ...AND A SENTENCE IS NOT A HEADER.  Only Lattice/Properties/pbc
        # are cut, so a human comment keeps its own `=`.
        p = self._pair(tmp_path, "human.xyz", "anneal at T=300K, run 3")
        assert codec.load(p).title == "anneal at T=300K, run 3"

        # 3. THE SIDECAR DOES NOT CARRY IT -- a second home for one string
        # already in the file beside it.
        p = self._pair(tmp_path, "named.xyz", "water dimer")
        codec.write(codec.load(p), p)
        import json
        assert "title" not in json.loads(
            molstruct.sidecar_path_for(p).read_text()), \
            "the comment line was copied into the sidecar"

        # 4. AND AN EDIT TO THAT LINE IS HONOURED -- the one line of a
        # structure file a person can obviously edit.  Written here THROUGH
        # the codec so a sidecar exists to be overridden.
        s = codec.load(self._pair(tmp_path, "src.xyz", "before"))
        s.regions = {"L": [0]}                    # forces a real sidecar
        codec.write(s, tmp_path / "edited.xyz")
        assert molstruct.sidecar_path_for(tmp_path / "edited.xyz").exists()
        lines = (tmp_path / "edited.xyz").read_text().split("\n")
        lines[1] = "EDITED BY HAND"
        (tmp_path / "edited.xyz").write_text("\n".join(lines))
        back = codec.load(tmp_path / "edited.xyz")
        assert back.title == "EDITED BY HAND", \
            f"the sidecar overrode the comment line: {back.title!r}"
        assert back.regions == {"L": [0]}, \
            "the sidecar stopped being applied at all"

    @pytest.mark.parametrize("door", [_through_the_file_load,
                                      _through_the_paste,
                                      _through_the_upload],
                             ids=["the file load", "the paste", "the upload"])
    def test_an_engine_records_title_reads_back_alone(
            self, tmp_path, isolated_projects_root, web_client, door):
        """`model/overview.md` § 2.2b, the files table: an engine's record
        says in its comment line, after the title, which index its atoms are
        listed by; read back, the title is the line without it -- through
        every door that reads a structure's text, the codec's one text read
        (`StructureCodec.read_document`).  THE SILENT FAILURE (to 2.69.19):
        the paste and the upload parsed the text themselves, so the record's
        words stayed in the title, and an uploaded copy -- a user's pair --
        said in its file that its atoms were listed by engine index.  The
        file load is the control row: it read the title so before."""
        from support.road import co2_in_engine_order
        built = co2_in_engine_order()
        built.title = "carbon dioxide"
        record = tmp_path / "junction.xyz"
        StructureCodec().write(built, record, engine_record=True)
        assert door(record, web_client, isolated_projects_root) == (
            "carbon dioxide")
