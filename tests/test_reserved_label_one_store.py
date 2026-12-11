"""A reserved label is an ordinary label, read and written through the label
store's own doors; what it means is one rule.

The contract (`web/molview.md` § 6.6, `model/structure-annotations.md` § 2):

> A reserved meaning costs a **name** — nothing else. The alternative, which
> this design rejects, is to give each special meaning its own field on the
> structure, its own door, its own kind of thing to filter by, its own key in
> the saved file, its own control in the panel, and a translation between the
> name the user sees and the name the field has.

`frozen_atoms` is the first reserved label: the atoms carrying it are held still by a
later calculation, which is why something downstream needs to collect them. That
is the ONLY thing it gets of its own — its meaning, one rule, `Structure.held_atoms`;
it is read (`label`) and written (`set_label`) as every label is, its name spelled
once, in its constant.

Until 2026-07-31 the backend had all five of the rejected things, and they had
already drifted into a live defect: `_expose_frozen_as_region` copied the frozen
set into the label store on `/api/selection/eval` and deliberately NOT on
`/api/selection/atoms`, because doing both would render an atom's frozen state
twice in the panel. Same structure, two answers, depending which route you asked.

These tests pin the properties that make that impossible to reintroduce, so they
are written against BEHAVIOUR — what a caller can observe — rather than against
the storage that currently produces it.
"""
from __future__ import annotations

import json

import pytest

from molbuilder.sidecars import molstruct
from molbuilder.structure import (FROZEN_FOR_SPECTRUM_LABEL, FROZEN_LABEL,
                                  Structure, held_atoms_in)
from molbuilder.workingcopy_structure import StructureCodec
from molbuilder.structure_pair import MolstructJsonError


def _labelled() -> Structure:
    """Three atoms, one ordinary label and the reserved one, written the way
    every label is written."""
    s = Structure.from_xyz("3\n\nC 0 0 0\nO 1 0 0\nH 0 1 0\n")
    s.set_label("L-electrode", [0])
    s.set_label(FROZEN_LABEL, [2, 1])
    return s


# --------------------------------------------------------------------- #
#  One store                                                            #
# --------------------------------------------------------------------- #

def test_the_reserved_label_lives_in_the_label_store_with_every_other_label():
    """"It is just another label, treated equally in format, storage and UI."

    Not "reachable from" the store — IN it, indistinguishable from a label a
    user typed. Anything that walks labels therefore sees it with no case.
    """
    s = _labelled()

    assert s.regions == {"L-electrode": [0], FROZEN_LABEL: [1, 2]}
    assert sorted(s.channels()) == ["L-electrode", FROZEN_LABEL]
    kinds = {name: ch.kind for name, ch in s.channels().items()}
    assert kinds[FROZEN_LABEL] == kinds["L-electrode"] == "tag", (
        f"the reserved label is a different KIND of thing: {kinds}"
    )


def test_a_walk_over_the_labels_needs_no_case_for_the_reserved_one():
    """The payoff, stated as the thing a caller does: ask each atom what it
    carries, and the reserved label is in the answer like any other name."""
    s = _labelled()

    assert s.atom_annotations(0) == {"L-electrode": True}
    assert s.atom_annotations(1) == {FROZEN_LABEL: True}
    assert s.atom_annotations(2) == {FROZEN_LABEL: True}


def test_there_is_no_second_place_the_fact_is_kept():
    """The whole defect in one assertion: if a second store existed, the two
    could disagree — and the only way to be sure they cannot is for the second
    one not to exist. Checked on the serialised form, where a second store would
    have to surface as a second key."""
    meta = _labelled().metadata_to_dict()

    assert "frozen_atoms" not in meta, (
        f"a second home for the fact the label store already holds: {sorted(meta)}"
    )
    assert meta["regions"][FROZEN_LABEL] == [1, 2]


# --------------------------------------------------------------------- #
#  The store's reads                                                    #
# --------------------------------------------------------------------- #

def test_a_label_read_is_a_cut_of_the_store_and_never_stale():
    """"A cut of the label store, not a second home." So it cannot be stale:
    write the label through the store's writer and the read already agrees,
    because there is nothing to keep in step.
    """
    s = _labelled()
    assert s.label(FROZEN_LABEL) == [1, 2]

    s.set_label(FROZEN_LABEL, [0])
    assert s.label(FROZEN_LABEL) == [0], "the read was stale"

    s.set_label(FROZEN_LABEL, [])
    assert s.label(FROZEN_LABEL) == []


def test_every_label_is_read_through_the_store_s_reads_and_none_edits_it():
    """`model/structure-annotations.md` § 2: a label's atoms are read through
    the store's one read (`label`), the store whole through `labels`, and a
    record's -- a sidecar's payload, a deck's ATOM-METADATA block -- through
    `labels_in`, each the same answer, ascending, none for a label it does
    not carry; and none of them hands back a list a caller can edit the store
    with.  THE SILENT FAILURE: a reader outside the module editing the labels
    through what it read, the structure and its saved record then
    disagreeing about which atoms a label holds."""
    from molbuilder.structure import labels_in
    s = _labelled()
    record = s.metadata_to_dict()

    assert s.label("L-electrode") == [0] and s.label("bridge") == []
    assert s.labels() == {"L-electrode": [0], FROZEN_LABEL: [1, 2]}
    assert labels_in(record) == s.labels()
    assert labels_in(None) == {} and labels_in({"frozen_atoms": [1]}) == {}

    s.label(FROZEN_LABEL).append(0)
    s.labels()["L-electrode"].append(2)
    assert s.labels() == {"L-electrode": [0], FROZEN_LABEL: [1, 2]}, (
        "a read mutated the structure")


def test_the_one_writer_normalises_the_reserved_label_as_every_label():
    """The write side: the store's one writer. What it produces for the
    reserved label is indistinguishable from a label written any other way."""
    s = Structure.from_xyz("3\n\nC 0 0 0\nO 1 0 0\nH 0 1 0\n")

    s.set_label(FROZEN_LABEL, [2, 1, 1])              # unsorted, duplicated

    assert s.regions == {FROZEN_LABEL: [1, 2]}, "not normalised like other labels"


def test_clearing_the_label_removes_it_rather_than_storing_an_empty_one():
    """"Carries no label" and "carries an empty label" must not both exist, or
    every reader needs to know which one means what."""
    s = _labelled()

    s.set_label(FROZEN_LABEL, [])

    assert FROZEN_LABEL not in s.regions
    assert s.label(FROZEN_LABEL) == []


def test_the_name_has_exactly_one_spelling():
    """A reserved meaning costs a name — ONE. The label kept the name it always
    had; what the second storage added was a SECOND spelling for the same fact,
    a `frozen` flag channel synthesised beside the label, and an alias between
    them at every boundary that touched both."""
    s = _labelled()

    assert FROZEN_LABEL in s.regions
    assert FROZEN_LABEL in s.metadata_to_dict()["regions"]
    assert FROZEN_LABEL in s.channels()


# --------------------------------------------------------------------- #
#  Every label operation applies to it identically                      #
# --------------------------------------------------------------------- #

def test_deleting_atoms_remaps_the_reserved_label_by_the_same_rule():
    """§ 2.1: a channel that is not remapped silently points at the wrong
    atoms — and for THIS label that means the wrong atoms are held still in
    someone's relaxation."""
    from molbuilder.modify import delete_atoms
    s = Structure.from_xyz("4\n\nC 0 0 0\nO 1 0 0\nH 0 1 0\nN 0 0 1\n")
    s.set_label("keep", [0, 3])
    s.set_label(FROZEN_LABEL, [1, 3])

    after = delete_atoms(s, [0])            # everything shifts down by one

    assert after.regions["keep"] == [2]
    assert after.label(FROZEN_LABEL) == [0, 2], (
        "the reserved label did not follow the atoms it was on"
    )


def test_concatenating_offsets_the_reserved_label_by_the_same_rule():
    a = Structure.from_xyz("2\n\nC 0 0 0\nO 1 0 0\n")
    a.set_label(FROZEN_LABEL, [1])
    b = Structure.from_xyz("2\n\nH 0 1 0\nN 0 0 1\n")
    b.set_label("second", [0])
    b.set_label(FROZEN_LABEL, [0])

    merged = Structure.concat([a, b])

    assert merged.label(FROZEN_LABEL) == [1, 2]
    assert merged.regions["second"] == [2]


def test_copying_carries_it_without_being_told_about_it():
    """`copy()` names no field for it — it carries the label store, and the
    reserved label is in there."""
    s = _labelled()
    assert s.copy().label(FROZEN_LABEL) == [1, 2]
    assert s.translated([1.0, 0.0, 0.0]).label(FROZEN_LABEL) == [1, 2]


def test_it_is_validated_by_the_same_validator_as_every_other_label():
    """One validator, because one store. An out-of-range index is refused with
    the same message a bad `L-electrode` index gets."""
    s = Structure.from_xyz("2\n\nC 0 0 0\nO 1 0 0\n")

    with pytest.raises(ValueError, match=r"is not one of the"):
        s.regions = {FROZEN_LABEL: [5]}
        s.__post_init__()


def test_the_one_writer_asks_the_one_index_rule_and_changes_nothing_refused():
    """`model/structure-annotations.md` § 2: a write of the reserved label
    is checked as every label is -- a text or an atom the structure does not
    have refused at the write -- takes any list of indices a script holds (a
    numpy array, a set), and a refused write leaves the label as it was.
    THE SILENT FAILURE: "1" stored as atom 1 and atom 99 stored unchecked
    (a rule of the writer's own beside the store's), or a refusal that kept
    the bad value."""
    import numpy as np
    s = Structure.from_xyz("3\n\nC 0 0 0\nO 1 0 0\nH 2 0 0\n")
    s.set_label(FROZEN_LABEL, {2, 0})
    assert s.label(FROZEN_LABEL) == [0, 2]
    s.set_label(FROZEN_LABEL, np.where(np.array([1, 0, 1]) > 0)[0])
    assert s.label(FROZEN_LABEL) == [0, 2]
    for bad, words in ((["1"], "is not a whole number"),
                       ([99], "is not one of the")):
        with pytest.raises(ValueError, match=words):
            s.set_label(FROZEN_LABEL, bad)
        assert s.label(FROZEN_LABEL) == [0, 2], "a refused write changed the label"


def test_an_extra_channel_may_not_shadow_it_any_more_than_another_label():
    """`annotations` holds channels BESIDE the labels; a name already taken by a
    label is refused — and the reserved label is a label, so it is covered by
    that one rule rather than by a clause of its own."""
    s = _labelled()

    with pytest.raises(ValueError, match=r"already a label"):
        s.set_channel(FROZEN_LABEL, __import__(
            "molbuilder.structure", fromlist=["AtomChannel"]).AtomChannel("tag", [0]))


# --------------------------------------------------------------------- #
#  The saved file                                                       #
# --------------------------------------------------------------------- #

def test_the_saved_file_keeps_one_key_for_labels(tmp_path):
    """"Its own key in the saved file" is one of the five things the design
    rejects. A saved structure has a label store and nothing beside it."""
    target = tmp_path / "labelled.xyz"
    StructureCodec().write(_labelled(), target)

    saved = json.loads(molstruct.sidecar_path_for(target).read_text("utf-8"))

    assert "frozen_atoms" not in saved, f"a second key: {sorted(saved)}"
    assert saved["regions"][FROZEN_LABEL] == [1, 2]


def test_a_saved_structure_comes_back_the_same(tmp_path):
    target = tmp_path / "round.xyz"
    StructureCodec().write(_labelled(), target)

    back = StructureCodec().load(target)

    assert back.regions == {"L-electrode": [0], FROZEN_LABEL: [1, 2]}
    assert back.label(FROZEN_LABEL) == [1, 2]


def test_a_saved_pair_keeps_both_held_labels_on_their_atoms(tmp_path):
    """`model/structure-annotations.md` § 2, `model/structure-molstruct.md`:
    the second held label is an ordinary label too -- written to the pair's
    one label store and read back on the same atoms, as every label is; the
    atoms held, the module's one rule, are `frozen_atoms`' for every
    calculation and both labels' for a spectrum's, of the structure and of the
    saved payload alike.  THE SILENT FAILURE: a structure saved for its
    vibration coming back with the spectrum's atoms free."""
    target = tmp_path / "held-twice.xyz"
    s = _labelled()
    s.set_label(FROZEN_FOR_SPECTRUM_LABEL, [0])
    StructureCodec().write(s, target)

    back = StructureCodec().load(target)
    saved = molstruct.load(molstruct.sidecar_path_for(target))

    assert back.regions == {"L-electrode": [0], FROZEN_LABEL: [1, 2],
                            FROZEN_FOR_SPECTRUM_LABEL: [0]}, back.regions
    for held in (back.held_atoms, lambda **asked: held_atoms_in(saved,
                                                                **asked)):
        assert held(for_spectrum=False) == [1, 2]
        assert held(for_spectrum=True) == [0, 1, 2]


def test_the_held_read_works_on_a_saved_payload_too():
    """The same "one place spells the name" rule, one level down: code holding a
    sidecar dict rather than a Structure asks the structure module's read of
    a record (`structure.held_atoms_in`) instead of reaching into `regions`
    for the name."""
    assert held_atoms_in({"regions": {FROZEN_LABEL: [1, 2]}},
                         for_spectrum=False) == [1, 2]
    assert held_atoms_in({"regions": {"L-electrode": [0]}},
                         for_spectrum=False) == []
    assert held_atoms_in({"frozen_atoms": [1, 2]}, for_spectrum=False) == [], (
        "a top-level key is not a place the fact lives"
    )
    assert held_atoms_in(None, for_spectrum=True) == []


# --------------------------------------------------------------------- #
#  Every route gives the same answer                                    #
# --------------------------------------------------------------------- #

@pytest.fixture
def served(isolated_projects_root):
    """A labelled structure inside the test's own projects tree, the one door
    pointed at it (`isolated_projects_root`), and a client -- these routes
    resolve a path against the projects tree, so a path outside it is
    refused."""
    from molbuilder.web.app import create_app

    xyz = isolated_projects_root / "labelled.xyz"
    StructureCodec().write(_labelled(), xyz)
    return create_app(config={}).test_client(), str(xyz.resolve())


def _atoms_as_loaded(client, path):
    """The atoms the load door answers, each with the labels it carries --
    read from the one label store the answer's structure holds (label ->
    its atoms), as MolView reads them (`model-jobs.js`)."""
    answer = client.post("/api/build/load", json={"path": path}).get_json()
    assert answer.get("ok"), answer
    structure = answer["structure"]
    labels = [[] for _ in structure["elements"]]
    for name, idxs in structure["metadata"]["regions"].items():
        for i in idxs:
            labels[i].append(name)
    return [{"index": i, "element": el, "labels": labels[i]}
            for i, el in enumerate(structure["elements"])]


def test_an_atom_carries_the_reserved_label_once_and_only_as_a_label(served):
    """THE regression this closes. The atom list used to carry the fact twice --
    a `frozen_atoms` tag AND an `is_frozen` flag -- which double-rendered in the
    panel, and the workaround was to withhold the tag on this route only.

    One representation: the label, in the one label store the answer's
    structure carries -- no key of its own beside it.
    """
    client, path = served
    # Through /api/build/load -- the door the browser actually uses; its
    # structure is `_shared.structure_answer`'s, the one shape every response
    # that carries a structure answers.
    answer = client.post("/api/build/load", json={"path": path}).get_json()
    assert answer.get("ok"), answer
    structure = answer["structure"]

    for where in (answer, structure, structure["metadata"]):
        assert "is_frozen" not in where and "frozen_atoms" not in where, (
            f"the fact is kept twice: {sorted(where)}")
    assert structure["metadata"]["regions"] == {
        "L-electrode": [0], FROZEN_LABEL: [1, 2]}


def test_filtering_by_the_reserved_label_needs_no_case_of_its_own(served):
    """"Filtering for frozen atoms needs no case of its own" (§ 9.5). The
    by-label rule that finds `L-electrode` finds this with the same rule and the
    same name -- nothing synthetic injected onto the structure first."""
    client, path = served
    # The atoms come from the load door, as they do in the browser: MolView
    # holds the structure and hands the filter the atoms it is showing.
    atoms = _atoms_as_loaded(client, path)

    def by_label(name):
        answer = client.post("/api/selection/eval", json={
            "atoms": atoms,
            "rule": {"op": "by_region", "name": name},
        }).get_json()
        assert answer.get("ok"), answer
        return answer["selected_indices"]

    assert by_label(FROZEN_LABEL) == [1, 2]
    assert by_label("L-electrode") == [0]


# --------------------------------------------------------------------- #
#  The gate: what crosses it, and what it refuses                       #
# --------------------------------------------------------------------- #

def test_the_metadata_dict_has_exactly_these_members():
    """The shape at the gate, pinned by MEMBERSHIP. `metadata_to_dict` writes
    this set and `apply_metadata_dict` accepts it; naming it in one place is
    what stops a writer and a reader enumerating different sets, which is how
    `cell_origin` was dropped on reload."""
    from molbuilder.structure import METADATA_FIELDS

    written = _labelled().metadata_to_dict()

    assert set(written) == set(METADATA_FIELDS), (
        f"the writer and the declared field set disagree: "
        f"written={sorted(written)} declared={sorted(METADATA_FIELDS)}"
    )
    # STATED, not just compared to itself.  The assertion above checks the
    # writer against the constant; this one pins what the constant IS, so
    # adding a field to both at once still forces a conscious edit here.
    # `model/structure.md` § 2.2: "`regions`, `cell`, `engine_offset`,
    # `offset_by`, `axis_kind`, `vacuum`, `annotations`, `customized`
    # (§ 2.2d), `atom_order` and `order_unstated`".
    assert set(METADATA_FIELDS) == {"regions", "cell", "engine_offset",
                                    "offset_by", "axis_kind", "vacuum",
                                    "annotations", "customized",
                                    "atom_order", "order_unstated"}
    assert "frozen_atoms" not in METADATA_FIELDS, (
        "the reserved label is a member of `regions`, not a field beside it"
    )


def test_the_gate_refuses_a_key_it_cannot_honour():
    """A key the gate does not know is a fact the caller believes it stored.
    Dropping it silently is how a structure reaches a calculation with labels
    nobody noticed were gone -- which is exactly what `frozen_atoms` did for one
    afternoon while it was still being sent."""
    s = Structure.from_xyz("2\n\nC 0 0 0\nO 1 0 0\n")

    with pytest.raises(ValueError, match=r"unknown key 'frozen_atoms'"):
        s.apply_metadata_dict({"regions": {}, "frozen_atoms": [0]})
    # A typo is named with the key it is close to (`job-contracts.md` § 6.1).
    with pytest.raises(ValueError, match=r"unknown key 'regoins' "
                                         r"\(did you mean 'regions'\?\)"):
        s.apply_metadata_dict({"regoins": {"typo": [0]}})


def test_the_gate_checks_the_label_store_to_its_depth():
    """A dict is not validated by looking at its top level. Each of these is
    accepted by a `for i in idxs: int(i)` walk and means something the caller
    never asked for."""
    def refused(regions):
        with pytest.raises((ValueError, TypeError)):
            Structure(elements=["C"] * 4, positions=[[0., 0., 0.]] * 4,
                      regions=regions)

    refused("not a dict")
    refused({"": [0]})                  # empty label
    refused({"x": "012"})               # a str iterates into atoms 0, 1, 2
    refused({"x": {"a": 1}})            # a dict iterates its keys
    refused({"x": ["2"]})               # a string index from a JSON round trip
    refused({"x": [1.7]})               # would truncate to atom 1, silently
    refused({"x": [True]})              # bool is an int; would mean atom 1
    refused({"x": [9]})                 # out of range

    ok = Structure(elements=["C"] * 4, positions=[[0., 0., 0.]] * 4,
                   regions={"x": [2, 0, 0]})
    assert ok.regions == {"x": [0, 2]}, "the one accepted form normalises"


def test_the_sidecar_payload_has_exactly_these_members(tmp_path):
    """The shape on disk, pinned by membership: the structure's fields plus the
    envelope the sidecar layer owns, and nothing else. A stray key is refused on
    read rather than ignored -- a key nobody reads is metadata the writer thinks
    it saved.  What a file states of the metadata is every field but the
    view's (`model/structure.md` § 2.2, `FILE_FIELDS`)."""
    from molbuilder.structure import FILE_FIELDS

    target = tmp_path / "pinned.xyz"
    StructureCodec().write(_labelled(), target)
    saved = json.loads(molstruct.sidecar_path_for(target).read_text("utf-8"))

    assert set(saved) == set(FILE_FIELDS) | set(molstruct.ENVELOPE_KEYS), (
        f"the sidecar's members drifted: {sorted(saved)}"
    )
    assert saved["regions"] == {"L-electrode": [0], FROZEN_LABEL: [1, 2]}

    # A second frozen list, put in by hand: the read door refuses it rather than
    # drop atoms the person believes are held.
    molstruct.sidecar_path_for(target).write_text(
        json.dumps(dict(saved, frozen_atoms=[0])), "utf-8")
    with pytest.raises(MolstructJsonError, match=r"unknown key 'frozen_atoms'"):
        StructureCodec().load(target)


def test_a_deck_label_block_is_validated_like_a_sidecar_one():
    """`apply_atom_metadata` reads the ATOM-METADATA block out of a generated
    deck. It used to assign `regions` / `annotations` straight onto the
    structure, skipping `_validate_regions` -- so a block naming an atom the
    structure does not have was ACCEPTED, and surfaced later on the next
    `copy()`, far from the file that caused it.

    Measured 2026-09-22 on a 2-atom structure with a region naming atom 99:
    the deck reader took it, `apply_metadata_dict` refused it by name.

    It could not simply call that door, because `apply_metadata_dict` is a
    FULL REPLACE and a deck block is a PARTIAL -- labels only. So the block
    is COMPLETED from what the structure already holds, which is why the
    second half of this test matters as much as the first.
    """
    import numpy as _np
    from molbuilder.structure import Structure as _S

    bad = _S(elements=["H", "H"], positions=_np.array([[0., 0, 0], [1., 0, 0]]))
    with pytest.raises(ValueError, match="is not one of the"):
        bad.apply_atom_metadata({"n_atoms_total": 2,
                                 "regions": {"lead": [0, 99]}})

    # AND THE REST OF THE METADATA SURVIVES.  A full replace with a
    # labels-only block would have reset these to their defaults.
    keeps = _S(elements=["H", "H"], positions=_np.array([[0., 0, 0], [1., 0, 0]]),
               cell=_np.diag([9., 9, 9]), vacuum=(4.0, 4.0, 4.0),
               axis_kind=("periodic", "periodic", "transport"),
               engine_offset=_np.array([1.0, 1.0, 1.0]))
    keeps.apply_atom_metadata({"n_atoms_total": 2, "regions": {"lead": [0]}})
    assert keeps.regions == {"lead": [0]}
    assert keeps.cell is not None
    assert _np.allclose(keeps.engine_offset, [1.0, 1.0, 1.0]), \
        "the deck's label block reset an origin the person assigned"
    assert keeps.vacuum == (4.0, 4.0, 4.0)
    assert keeps.axis_kind == ("periodic", "periodic", "transport")
