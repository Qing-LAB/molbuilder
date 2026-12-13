"""Tests for the ``.molstruct.json`` sidecar parser.

The sidecar travels alongside an XYZ + carries the region labels +
frozen-atom indices that XYZ can't represent.  We pin three contracts:

  1.  Round-trip identity: to_dict -> save -> load -> apply matches.
  2.  Strict validation: malformed sidecars raise MolstructJsonError
      with a message pointing at the file.
  3.  Invariant pinning: n_atoms_total catches a sidecar applied to a
      structure of another size.  The geometry hash's comparison is the
      read door's, `tests/test_geometry_pin.py`.
"""

from __future__ import annotations

import json as _json
from pathlib import Path

import numpy as np
import pytest

from molbuilder.sidecars import molstruct as msj
from molbuilder.structure import FROZEN_LABEL, Structure, held_atoms_in
from molbuilder.structure_pair import MolstructJsonError

#: A geometry hash's FORM -- what the sidecar's builder and reader check.
#: Whether one matches its file is the read door's question
#: (`StructureCodec.load`, `tests/test_geometry_pin.py`); nothing here
#: opens a pair through it.
_HASH = "b" * 64


# --------------------------------------------------------------------- #
#  Helpers                                                              #
# --------------------------------------------------------------------- #


def _toy_xyz_text(n: int = 4) -> str:
    """Tiny synthetic XYZ -- N carbons on a line: a real file for the
    pair to be written beside."""
    lines = [f"{n}", "synthetic"]
    for i in range(n):
        lines.append(f"C   {float(i):.3f}   0.000   0.000")
    return "\n".join(lines) + "\n"


def _as_listed(n: int) -> dict:
    """The atom index map a pair's writer states of a person's structure,
    ``n`` atoms listed by user index (`model/overview.md` § 2.2b) -- in
    every pair since version 15 (`structure-molstruct.md` § 2)."""
    from molbuilder.atom_permutation import AtomIndexMap
    return AtomIndexMap.of_user_structure(n).to_dict()


def _on_disk(side: Path, payload: dict) -> None:
    """A sidecar in the file, in the one serialisation (`dumps`)."""
    side.write_text(msj.dumps(payload), encoding="utf-8")


def _write_xyz(tmp_path: Path, n: int = 4) -> Path:
    p = tmp_path / "synthetic.xyz"
    p.write_text(_toy_xyz_text(n))
    return p


# --------------------------------------------------------------------- #
#  Path helper                                                          #
# --------------------------------------------------------------------- #


class TestSidecarPathFor:
    def test_plain_xyz(self, tmp_path):
        """The sidecar's name is the structure's name with its suffix REPLACED by
        `.molstruct.json`.

        The pair is linked by filename and by nothing else (`structure-molstruct.md`
        section 6), so a namer that appended rather than replaced would write
        `relaxed.xyz.molstruct.json` -- which the loader never finds, and every region
        label and frozen-atom index on that structure is silently gone at the next
        load.
        """
        p = tmp_path / "relaxed.xyz"
        assert msj.sidecar_path_for(p).name == "relaxed.molstruct.json"

    def test_compound_suffix(self, tmp_path):
        """``job.spectra.xyz`` -> ``job.spectra.molstruct.json``.
        ``Path.with_suffix`` chaining would have eaten ``.spectra``."""
        p = tmp_path / "job.spectra.xyz"
        assert msj.sidecar_path_for(p).name == "job.spectra.molstruct.json"

    def test_no_suffix(self, tmp_path):
        """A structure file with no extension still gets `<name>.molstruct.json`.

        The suffix-replacement path has to handle "there is no suffix" without
        producing a name-less dotfile and without leaving the pair unmatched. Same
        pairing rule as `test_plain_xyz` (`structure-molstruct.md` § 5); this is
        the branch `Path.with_suffix` gets wrong in the opposite direction from the
        compound-suffix case beside it.
        """
        p = tmp_path / "bridge"
        assert msj.sidecar_path_for(p).name == "bridge.molstruct.json"


# --------------------------------------------------------------------- #
#  to_dict (canonical builder)                                          #
# --------------------------------------------------------------------- #


class TestToDict:
    def test_minimum_required_fields(self):
        """The canonical builder writes the schema version, the two integrity fields and
        an EMPTY label store -- and no second home for frozen atoms.

        `assert "frozen_atoms" not in d` is the load-bearing line: the reserved label
        lives inside `regions`, one store (`structure-annotations.md` § 2). A
        builder that also wrote a top-level key would produce files whose two copies
        can disagree -- the schema-3 shape `load` refuses outright
        (`structure-molstruct.md` § 2).
        """
        d = msj.to_dict(n_atoms_total=4, geometry_hash="a" * 64)
        assert d["schema_version"] == msj.SCHEMA_VERSION
        assert d["n_atoms_total"]  == 4
        assert d["geometry_hash"] == "a" * 64
        assert d["regions"]        == {}
        assert "frozen_atoms" not in d      # one label store, one key
        assert d["created_by"] == "molbuilder"

    def test_the_writer_states_the_moment_it_writes(self):
        """`created_at` is the moment the pair is written, ISO-8601 in UTC with
        its ``Z`` -- stamped by the one writer (`StructureCodec.pair`), never
        by the builder, which a read asks too.  THE SILENT FAILURE: a pair
        written with no moment, or one in local time two files cannot be
        compared by."""
        import re
        from molbuilder.structure import Structure
        from molbuilder.workingcopy_structure import StructureCodec
        pair = StructureCodec().pair(
            Structure.from_xyz("2\n\nC 0 0 0\nO 1 0 0\n"))
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
                            pair.sidecar["created_at"] or ""), pair.sidecar

    def test_regions_sorted_and_deduped(self):
        """Region indices are normalised to sorted, unique order at BUILD time.

        Sidecars are compared for equality (the round-trip and hash tests below) and
        walked in order by the engine emitters. Without normalisation two sidecars
        naming the same atoms in a different order are different files, and a
        duplicated index emits the same atom twice into a constraint block.
        `structure-molstruct.md` § 1.
        """
        d = msj.to_dict(
            {"regions": {"L-electrode": [3, 1, 1, 0]}},
            n_atoms_total=10, geometry_hash=_HASH,
        )
        assert d["regions"]["L-electrode"] == [0, 1, 3]

    def test_the_reserved_label_is_sorted_and_deduped_like_any_other(self):
        """It goes through the same normalisation as `L-electrode` above,
        because it goes through the same store."""
        d = msj.to_dict(
            {"regions": {"frozen_atoms": [5, 1, 1, 0]}},
            n_atoms_total=10, geometry_hash=_HASH,
        )
        assert d["regions"]["frozen_atoms"] == [0, 1, 5]
        assert held_atoms_in(d, for_spectrum=False) == [0, 1, 5]

    def test_region_out_of_range_raises(self):
        """A label naming an atom the structure does not have is REFUSED at build time.

        `n_atoms_total` is the bound, and an index past it means the labels were built
        against a different structure. Caught here rather than at engine-load, where
        it would surface as a constraint on a nonexistent atom -- the same class of
        staleness the geometry hash exists for (`structure-molstruct.md` § 3).
        """
        with pytest.raises(MolstructJsonError, match="is not one of the"):
            msj.to_dict(
                {"regions": {"L-electrode": [5]}},
                n_atoms_total=3, geometry_hash=_HASH,
            )

    def test_region_overlap_is_allowed(self):
        """Multi-label model: an atom may carry several region tags
        at once.  Engines that need a disjoint partition validate
        that separately at engine-load time."""
        d = msj.to_dict(
            {"regions": {"a": [0, 1], "b": [1, 2]}},
            n_atoms_total=4, geometry_hash=_HASH,
        )
        assert d["regions"]["a"] == [0, 1]
        assert d["regions"]["b"] == [1, 2]

    def test_empty_label_raises(self):
        """An empty-string label is refused.

        `""` is what an unfilled name box produces. Accepted, it enters the one label
        store as a real channel (`structure-annotations.md` § 2), draws a
        nameless row in the filter panel, and rides into the script's ATOM-METADATA
        block (`job-contracts.md` § 3.4) as a region nothing can refer to.
        """
        with pytest.raises(MolstructJsonError, match="non-empty"):
            msj.to_dict(
                {"regions": {"": [0]}},
                n_atoms_total=3, geometry_hash=_HASH,
            )

    def test_bad_n_atoms_raises(self):
        """A negative atom count is refused at build.

        `n_atoms_total` is one of the two integrity pins: `apply_to_structure`
        compares it against the structure it is applied to and refuses on mismatch
        (`structure-molstruct.md` § 3). A negative value can never match, so the
        pin would refuse every load instead of catching a real edit -- and a pin that
        fires always gets switched off.
        """
        with pytest.raises(MolstructJsonError, match="non-negative"):
            msj.to_dict(n_atoms_total=-1, geometry_hash=_HASH)

    def test_bad_hash_raises(self):
        """`geometry_hash` must look like a hash, refused at build if it does not.

        The sidecar's own reader deliberately does NOT compare the hash -- the read
        door compares it against the geometry it loaded (`structure-molstruct.md`
        § 3). That makes the build-time format gate the only place a junk value is
        caught; written through, it would be compared later and never match, turning
        the staleness check into an unconditional refusal.
        """
        with pytest.raises(MolstructJsonError, match="hex string"):
            msj.to_dict(n_atoms_total=3, geometry_hash="short")


# --------------------------------------------------------------------- #
#  Save + load round-trip                                               #
# --------------------------------------------------------------------- #


class TestWrittenThenLoaded:
    def test_round_trip_identity(self, tmp_path):
        """Every field except the generated timestamp survives being written and loaded.

        The sidecar carries the region labels and frozen atoms that XYZ cannot
        represent (`structure-molstruct.md` § 1), and there is no second copy to
        recover from: anything the codec drops on the way through is a label silently
        gone by the next load. `created_at` is excluded because it is generated per
        build rather than carried.
        """
        xyz = _write_xyz(tmp_path, n=6)
        payload = msj.to_dict(
            {"regions": {"L-electrode": [0, 1], "R-electrode": [4, 5],
                         "bridge": [2, 3], "frozen_atoms": [0, 5]}},
            n_atoms_total=6,
            geometry_hash=_HASH,
            atom_index_map=_as_listed(6),
        )
        side = msj.sidecar_path_for(xyz)
        _on_disk(side, payload)
        loaded = msj.load(side)
        # Everything except created_at (timestamp) should match:
        for key in ("schema_version", "n_atoms_total", "geometry_hash",
                    "regions", "created_by"):
            assert loaded[key] == payload[key]

    def test_load_accepts_utf8_bom(self, tmp_path):
        """Regression for the same audit: ``load`` used to call
        ``read_text()`` without ``encoding="utf-8-sig"``, so a file
        with a BOM (some Windows editors inject one) read its first
        bytes as garbage characters.  Pin BOM tolerance.
        """
        xyz = _write_xyz(tmp_path, n=4)
        side = msj.sidecar_path_for(xyz)
        payload = msj.to_dict(
            {"regions": {"L-electrode": [0, 1]}},
            n_atoms_total=4,
            geometry_hash=_HASH,
            atom_index_map=_as_listed(4),
        )
        # Write the payload with a UTF-8 BOM prepended — simulates a
        # sidecar that was hand-edited in an editor that always emits
        # a BOM.
        import json as _json
        bom = "﻿"
        side.write_text(bom + _json.dumps(payload), encoding="utf-8")
        loaded = msj.load(side)
        assert loaded["regions"] == {"L-electrode": [0, 1]}


# --------------------------------------------------------------------- #
#  load() error paths                                                   #
# --------------------------------------------------------------------- #


class TestLoadErrors:
    def test_missing_file(self, tmp_path):
        """A missing sidecar raises `MolstructJsonError`, not a bare `OSError`.

        Every caller of `load` catches this module's own error type; an `OSError`
        escaping it reaches a route as a 500 and the CLI as a traceback. The message
        names the file, which is what tells a person WHICH pair is broken when a
        project holds dozens.
        """
        with pytest.raises(MolstructJsonError, match="failed to read"):
            msj.load(tmp_path / "missing.molstruct.json")

    def test_invalid_json(self, tmp_path):
        """Malformed JSON is reported as a sidecar error naming the file, not as a raw
        `JSONDecodeError`.

        Sidecars are hand-editable text, so a truncated write or a manual edit is the
        expected failure -- and the person needs to be told which file, which the
        underlying decode error does not say. `structure-molstruct.md` § 2,
        "what refused means at each surface".
        """
        p = tmp_path / "bad.molstruct.json"
        p.write_text("{not json,,,")
        # THE FILE NAMED (`job-contracts.md` § 6.1: the reader that asked
        # names the file); the words are the record reader's.
        with pytest.raises(MolstructJsonError, match=r"bad\.molstruct\.json"):
            msj.load(p)

    def test_top_level_must_be_object(self, tmp_path):
        """A JSON array (or any non-object) at the top level is refused at the door.

        The rest of the reader indexes the payload by key, so a list would raise a
        `TypeError` deep inside the field walk instead -- and the message would name
        a field rather than the real problem. `structure-molstruct.md` § 1 fixes
        the envelope as an object.
        """
        p = tmp_path / "bad.molstruct.json"
        p.write_text('[1, 2, 3]')
        with pytest.raises(MolstructJsonError, match=r"bad\.molstruct\.json"):
            msj.load(p)


    def test_missing_required_field(self, tmp_path):
        """A current sidecar missing `geometry_hash` is refused, and the message
        names the field.

        Every v13 writer states it (`structure-molstruct.md` § 3). A reader that
        tolerated an absent one would apply labels from a sidecar that cannot be
        checked against its structure -- precisely the stale-pair case the pin
        exists for.
        """
        p = tmp_path / "bad.molstruct.json"
        p.write_text(_json.dumps({
            "schema_version": msj.SCHEMA_VERSION,
            "n_atoms_total": 3,
            "n_frames_total": 1,
            # geometry_hash missing
        }))
        with pytest.raises(MolstructJsonError, match="geometry_hash"):
            msj.load(p)

    def test_load_propagates_error_with_path(self, tmp_path):
        """A validation failure inside `load` carries BOTH the file path and the
        underlying reason.

        The builder's own error says the index is not one of the atoms; without the path
        wrapped around it, a person with a project full of sidecars is told a rule was
        broken and not where. The end product asserted is the raised error's message,
        which is the only place the two facts meet.
        """
        from molbuilder.structure import Structure
        from molbuilder.workingcopy_structure import StructureCodec
        xyz = tmp_path / "bad.xyz"
        StructureCodec().write(Structure.from_xyz("2\n\nC 0 0 0\nO 1 0 0\n"), xyz)
        p = msj.sidecar_path_for(xyz)
        payload = _json.loads(p.read_text(encoding="utf-8"))
        payload["regions"] = {"L": [99]}  # out-of-range
        p.write_text(_json.dumps(payload), encoding="utf-8")
        with pytest.raises(MolstructJsonError) as exc:
            msj.load(p)
        # Path AND the underlying invariant should both appear:
        assert str(p) in str(exc.value)
        assert "is not one of the" in str(exc.value)


# --------------------------------------------------------------------- #
#  Apply to a Structure                                                 #
# --------------------------------------------------------------------- #


class TestApplyToStructure:
    def _struct(self, n: int = 4) -> Structure:
        return Structure(
            elements=["C"] * n,
            positions=np.zeros((n, 3)),
        )

    def test_applies_labels_and_frozen(self, tmp_path):
        """Applying a sidecar puts the labels on the Structure AND makes `frozen_atoms`
        read back from that same one store.

        `frozen_atoms` is a reserved LABEL, not a second field
        (`structure-annotations.md` sections 2 and 5), and this asserts it reads
        back as every label does after apply. A `regions` that carried the label
        while its read stayed empty emits a deck with nothing held fixed -- the
        run relaxes atoms the person pinned.
        """
        s = self._struct(n=4)
        data = msj.to_dict(
            {"regions": {"L-electrode": [0, 1], "R-electrode": [3],
                         "frozen_atoms": [0]}},
            n_atoms_total=4, geometry_hash=_HASH,
        )
        msj.apply_to_structure(s, data)
        assert s.regions == {"L-electrode": [0, 1], "R-electrode": [3],
                             "frozen_atoms": [0]}
        assert s.label(FROZEN_LABEL) == [0]

    def test_atom_count_mismatch_raises(self, tmp_path):
        """Applying a sidecar to a structure with a different atom count REFUSES.

        The integrity pin doing its job (`structure-molstruct.md` § 3): the
        indices in `regions` are positions in one specific atom list, so applying them
        to a structure that has since gained or lost atoms labels the WRONG atoms --
        silently, with every index still in range. The refusal says the labels "no
        longer point" at this structure.
        """
        s = self._struct(n=3)
        data = msj.to_dict(n_atoms_total=4, geometry_hash=_HASH)
        with pytest.raises(MolstructJsonError, match="no longer point"):
            msj.apply_to_structure(s, data)

    def test_empty_sidecar_is_a_clean_reset(self, tmp_path):
        """Loading an empty sidecar onto a Structure that already has
        labels should clear them (sidecar is the source of truth)."""
        s = Structure(
            elements=["C"] * 3, positions=np.zeros((3, 3)),
            regions={"junk": [0], FROZEN_LABEL: [2]},
        )
        data = msj.to_dict(n_atoms_total=3, geometry_hash=_HASH)
        msj.apply_to_structure(s, data)
        assert s.regions == {}
        assert s.label(FROZEN_LABEL) == []


class TestSchemaVersioning:
    """Every version of a pair is read, key by key, its version said
    (`structure-molstruct.md` § 2, `execution/job-contracts.md` § 6.1b)."""

    @staticmethod
    def _pair_of_version(tmp_path, version: int) -> Path:
        """A pair as its writer writes it, its sidecar then stating
        ``version`` -- every key as this molbuilder wrote it, its writer
        stated only where a pair of that version states one: none before
        the current version (`job-contracts.md` § 6.1b, a test row's
        older file)."""
        from molbuilder.persist import WRITTEN_BY
        from molbuilder.workingcopy_structure import StructureCodec
        pair = tmp_path / "pair.xyz"
        StructureCodec().write(Structure.from_xyz(_toy_xyz_text(3)), pair)
        side = msj.sidecar_path_for(pair)
        payload = _json.loads(side.read_text(encoding="utf-8"))
        payload["schema_version"] = version
        if version < msj.SCHEMA_VERSION:
            payload.pop(WRITTEN_BY, None)
        side.write_text(_json.dumps(payload), encoding="utf-8")
        return pair

    @staticmethod
    def _typed(capsys, *words):
        """`molbuilder <words>` by the command line's own door
        (`support.road.typed_here`): its exit and what it said, its notes
        among it (``note: ...`` after its answer)."""
        from support.road import typed_here
        got = typed_here(capsys, *words)
        return got.code, got.said

    @pytest.mark.parametrize("door", [
        "the codec's read", "molbuilder validate", "molbuilder modify"])
    def test_an_older_version_is_read_its_version_said(self, tmp_path,
                                                         capsys, door):
        """`structure-molstruct.md` § 2 (the user, 2026-12-11: *"i am just
        tired of keep version incompatibility while nothing really impacts
        calculation"*): a pair as the writer writes it, stating the version
        before this one's, is read at each door a person opens it by -- its
        labels and atoms as written -- its version said beside what was
        read: a script's warning, the command line's note.  THE SILENT
        FAILURE (2.87.0 to 2.107.0): every pair saved before 2026-11-04
        refused whole, though no key of it changed meaning."""
        from molbuilder.workingcopy_structure import StructureCodec
        pair = self._pair_of_version(tmp_path, msj.SCHEMA_VERSION - 1)
        words = (f"written as version {msj.SCHEMA_VERSION - 1}; this "
                 f"molbuilder writes version {msj.SCHEMA_VERSION}")
        if door == "the codec's read":
            with pytest.warns(UserWarning) as caught:
                assert StructureCodec().load(pair).n_atoms == 3
            said = " ".join(str(w.message) for w in caught)
        else:
            code, said = self._typed(capsys, *{
                "molbuilder validate": ("validate", pair),
                "molbuilder modify": ("modify", pair, tmp_path / "out.xyz",
                                      "--delete", "0", "--yes")}[door])
            assert code in (0, None), said
            assert (f"note: {pair.parent.name}/pair.molstruct.json: {words}"
                    in said), said
        assert words in said, said

    @pytest.mark.parametrize("door", [
        "the codec's read", "molbuilder validate"])
    def test_a_version_a_later_molbuilder_wrote_is_read_and_refused_acting(
            self, tmp_path, capsys, door):
        """`structure-molstruct.md` § 2, `execution/job-contracts.md`
        § 6.1b: a pair stating a version above this build's is read for the
        keys this molbuilder knows, said as a later molbuilder's; an acting
        verb refuses it -- this molbuilder cannot vouch for its keys -- its
        way on the molbuilder that wrote it.  The silent failure: a later
        pair called one saved before 2026-11-04, and told to be made
        again."""
        from molbuilder import persist
        from molbuilder.workingcopy_structure import StructureCodec
        pair = self._pair_of_version(tmp_path, msj.SCHEMA_VERSION + 1)
        if door == "the codec's read":
            with pytest.warns(UserWarning) as caught:
                assert StructureCodec().load(pair).n_atoms == 3
            said = " ".join(str(w.message) for w in caught)
        else:
            code, said = self._typed(capsys, "validate", pair)
            assert code in (0, None), said
        for words in (f"version {msj.SCHEMA_VERSION + 1}",
                      "written by a later molbuilder",
                      "the keys this molbuilder does not know are not read"):
            assert words in said, (words, said)
        with persist.acting("prep"), pytest.raises(persist.ActingRefused) as refused:
            StructureCodec().load(pair)
        said = " ".join(str(refused.value).split())
        for words in (f"version {msj.SCHEMA_VERSION + 1}",
                      "written by a later molbuilder than this one",
                      "open it with the molbuilder that wrote it"):
            assert words in said, (words, said)
        for words in ("before 2026-11-04", "Make the pair again"):
            assert words not in said, (words, said)

    def test_writes_the_reserved_label_into_the_one_label_store(self, tmp_path):
        """Canonical write: the reserved label is a label, and no top-level
        `frozen_atoms` key is written beside it -- a second home for one fact."""
        d = msj.to_dict(
            {"regions": {"L-electrode": [0], "frozen_atoms": [1, 2]}},
            n_atoms_total=3, geometry_hash=_HASH,
        )
        assert d["schema_version"] == msj.SCHEMA_VERSION
        assert d["regions"] == {"L-electrode": [0], "frozen_atoms": [1, 2]}
        assert "frozen_atoms" not in d


class TestPbcFollowsAxisKind:
    """Review F3: pbc is the DERIVED view of axis_kind, not of cell-presence."""

    def test_isolated_axis_keeps_pbc_false_despite_cell(self):
        """`pbc` is DERIVED from `axis_kind`, never from the presence of a cell.

        Review F3's defect: a structure carrying a cell read back as periodic in all
        three directions, so a molecule given a vacuum box for convenience was
        computed as a 3-D crystal -- k-point sampling and periodic images along an
        axis that is physically isolated. `model/structure-periodicity.md` owns the
        rule; this is the sidecar half of it.
        """
        d = msj.to_dict({"cell": [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
                         "axis_kind": ["periodic", "periodic", "isolated"]},
                        n_atoms_total=2, geometry_hash=_HASH)
        s = Structure.from_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n")
        msj.apply_to_structure(s, d)
        assert tuple(s.axis_kind) == ("periodic", "periodic", "isolated")
        # pbc follows axis_kind -- NOT all-True from cell-presence (the F3 bug)
        assert s.pbc() == (True, True, False)

    def test_celled_without_axis_kind_or_pbc_is_periodic(self):
        """A cell with no `axis_kind` and no `pbc` still reads as periodic in all three
        directions.

        The other half of F3: making `pbc` follow `axis_kind` must not turn every
        sidecar written before `axis_kind` existed into an isolated molecule. A cell
        and nothing else is exactly what a genuine crystal's sidecar looks like, and
        reading it as non-periodic drops the k-point sampling from a calculation that
        needs it. `model/structure-periodicity.md`.
        """
        d = msj.to_dict({"cell": [[10, 0, 0], [0, 10, 0], [0, 0, 10]]},
                        n_atoms_total=2, geometry_hash=_HASH)
        s = Structure.from_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n")
        msj.apply_to_structure(s, d)
        assert tuple(s.axis_kind) == ("periodic", "periodic", "periodic")
        assert s.pbc() == (True, True, True)


class TestInfoBlock:
    """Schema 9's `info` block (archive/2026-09-01-structure-info-plan.md): free-form,
    NON-structural, additive, never hashed."""

    def _struct(self):
        import numpy as np
        from molbuilder.structure import Structure
        return Structure(elements=["C", "C"],
                         positions=np.array([[0.0, 0, 0], [0, 0, 1.3]]),
                         regions={"L-electrode": [0]},
                         cell=np.eye(3) * 10)

    def test_info_rides_the_pair_whole(self, tmp_path):
        """The schema-9 `info` block survives a full `StructureCodec` write-then-load,
        nested structure and all.

        `info` is free-form and non-structural, so nothing in the load path validates
        it: a codec that flattened it, dropped a nested key, or wrote it lossily would
        lose the recorded calculation provenance with no error anywhere. Asserted
        through the shipped pair door rather than through `to_dict`.
        """
        from molbuilder.workingcopy_structure import StructureCodec
        s = self._struct()
        s = s.replace(info={"a_subsystem": {"engine": "siesta",
                                            "contract": {"basis_size": "DZP"}}})
        StructureCodec().write(s, tmp_path / "j.xyz")
        back = StructureCodec().load(tmp_path / "j.xyz")
        assert back.info == s.info

    def test_an_empty_store_writes_no_key(self, tmp_path):
        """An empty `info` store writes NO `info` key at all.

        Absent means "nothing recorded"; `{}` would mean "recorded, and it was
        empty". Writing the empty object makes every new pair differ on disk from a
        schema-8 one for no reason, and makes "was anything recorded here?"
        unanswerable from the file.
        """
        from molbuilder.workingcopy_structure import StructureCodec
        StructureCodec().write(self._struct(), tmp_path / "k.xyz")
        raw = _json.loads((tmp_path / "k.molstruct.json").read_text())
        assert "info" not in raw, (
            "absent means 'nothing recorded' -- an empty store must "
            "leave the file shaped like a schema-8 one")

    def test_info_never_enters_the_hash(self, tmp_path):
        """Two structures with the same atoms and different `info` have the SAME
        `geometry_hash`.

        `geometry_hash` answers "is this sidecar still about these atoms"
        (`structure-molstruct.md` § 3). `info` describes the structure rather
        than being part of it, so hashing it would make recording a note read as an
        edit -- every staleness check firing on a change that touched no atom.
        """
        from molbuilder.workingcopy_structure import StructureCodec
        a, b = self._struct(), self._struct()
        b = b.replace(info={"note": "recording MORE about the same atoms"})
        StructureCodec().write(a, tmp_path / "a.xyz")
        StructureCodec().write(b, tmp_path / "b.xyz")
        ha = msj.load(tmp_path / "a.molstruct.json")
        hb = msj.load(tmp_path / "b.molstruct.json")
        assert ha["geometry_hash"] == hb["geometry_hash"], (
            "info DESCRIBES the structure; it must not read as a "
            "different one")

    def test_an_unserialisable_value_refuses_at_write(self):
        """A value JSON cannot carry is refused when the payload is BUILT, not when it is
        written.

        `info` is free-form, so a caller can put anything in it. Failing later, inside
        the write, leaves the structure written and no sidecar beside it -- the unpaired
        state `structure-molstruct.md` § 5 exists to prevent -- plus a stray
        `.tmp` from the atomic-replace path. Refusing in `to_dict` means nothing has
        touched the disk yet.
        """
        with pytest.raises(MolstructJsonError, match="JSON"):
            msj.to_dict({"regions": {}}, n_atoms_total=1,
                        geometry_hash=_HASH,
                        info={"bad": object()})


class TestAnUnknownKeyIsRefused:
    """A key this project never wrote is said, never dropped unsaid -- and
    refused to an acting verb (`execution/job-contracts.md` § 6.1b).
    """

    @staticmethod
    def _current():
        import numpy as np
        from molbuilder.structure import Structure
        return Structure(elements=["C", "C"],
                         positions=np.array([[0.0, 0.0, 0.0],
                                             [0.0, 0.0, 1.2]]),
                         cell=np.diag([9.0, 9.0, 14.0]),
                         axis_kind=("periodic", "periodic", "transport"))

    def test_a_key_that_was_never_ours_is_still_refused(self, tmp_path):
        """A key this project never wrote is a fact the person believes
        they stored and this build cannot honour -- named, never dropped
        unsaid: the structure-side authority refuses it in a metadata dict;
        the door a user reaches (`StructureCodec.load`, which answers at
        `load_record`) says it and reads the rest, and refuses it to an
        acting verb (`execution/job-contracts.md` § 6.1b).
        """
        import json
        import numpy as np
        from molbuilder.structure import Structure
        from molbuilder.workingcopy_structure import StructureCodec

        s = Structure(elements=["C"], positions=np.zeros((1, 3)))
        with pytest.raises(ValueError, match="invented_by_nobody"):
            s.apply_metadata_dict({"invented_by_nobody": [1, 2, 3]})

        xyz = tmp_path / "j.xyz"
        StructureCodec().write(self._current(), xyz)
        side = tmp_path / "j.molstruct.json"
        payload = json.loads(side.read_text())
        payload["invented_by_nobody"] = [1, 2, 3]
        side.write_text(json.dumps(payload))
        with pytest.warns(UserWarning, match="invented_by_nobody") as caught:
            assert StructureCodec().load(xyz).n_atoms == 2
        assert any("not read" in str(w.message) for w in caught), caught
        from molbuilder import persist
        with persist.acting("prep"), pytest.raises(persist.ActingRefused,
                                             match="invented_by_nobody"):
            StructureCodec().load(xyz)
