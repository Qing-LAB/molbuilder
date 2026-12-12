"""Every engine is handed the design coordinates plus the engine offset, and
every deck says so -- `model/structure-periodicity.md` § 6.0.

Through the road: `molbuilder describe` of the structure's pair, then `jobset
prep task`, then the deck on disk.  Per engine:

* the invariant is coordinates + offset: the deck writes the design
  coordinates plus ``cell.engine_offset`` of the design structure -- one rigid
  translation, frozen atoms included -- and what it writes carries no offset
  of its own (zero at the hand-off: the correction applied);
* every atom is inside the cell, with equal margins along each lattice vector;
* the deck's ENGINE-OFFSET record states that same offset and that cell.
"""
from __future__ import annotations

from support.road import stage_file, water_with_an_assigned_origin

import ast
import re

import numpy as np
import pytest

from molbuilder import cell as cellmod
from molbuilder.deck_record import extract_engine_offset
from molbuilder.structure import FROZEN_LABEL, Structure

#: A skewed cell, as the 2026-09-25 junction's was.
_HEX = np.array([[8.651, 0.0, 0.0], [4.326, 7.492, 0.0], [0.0, 0.0, 14.0]])


def _slab():
    """A periodic structure on the skewed cell, authored AROUND the world
    origin -- how the junction builder authors -- so the offset that places
    it is far from zero.  Two atoms are frozen.

    Its widest gap along c is INSIDE it (7 Å between the S layers, against a
    2 Å seam), as the junction's Au-S contacts were wider than its seam: a
    rule that cut the cell at the widest gap would split it, and the
    invariant below would say so."""
    frac_ab = np.array([[0.0, 0.0], [0.95, 0.3], [0.05, 0.95], [0.5, 0.5]])
    xy = frac_ab @ _HEX[:2, :2] - np.array([5.0, 3.0])
    z = np.array([-6.0, 6.0, -3.5, 3.5])
    return Structure(elements=["Au", "Au", "S", "S"],
                     positions=np.column_stack([xy, z]), cell=_HEX.copy(),
                     axis_kind=("periodic", "periodic", "periodic"),
                     regions={FROZEN_LABEL: [0, 1]})


def _water():
    """A molecule that states no cell: its box is derived from its vacuum."""
    return Structure(elements=["O", "H", "H"],
                     positions=np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0],
                                         [-0.757, 0.586, 0.0]]),
                     vacuum=(5.0, 5.0, 5.0))


def _design(dest):
    """The ORIGINAL file -- the pair the description names, as prep reads it.
    The invariant is about files: its coordinates plus its offset."""
    from molbuilder.task import of as task_of
    from molbuilder.workingcopy_structure import StructureCodec
    return StructureCodec().load(dest / task_of(dest).structure.source)


def _assert_placed(design, written, text):
    """The invariant is coordinates + offset (user, 2026-09-25): the design
    coordinates plus their offset ARE what the deck writes, the deck's record
    states that correction, and what the deck writes carries no offset of its
    own -- zero at the hand-off, the correction applied."""
    offset = cellmod.engine_offset(design)
    assert np.linalg.norm(offset) > 1.0, "the fixture must be one the rule moves"
    np.testing.assert_allclose(written, design.positions + offset, atol=1e-7)
    record = extract_engine_offset(text)
    assert record is not None, "the deck carries no ENGINE-OFFSET record"
    np.testing.assert_allclose(record["applied_offset"], offset, atol=1e-7)
    # And the viewer draws what the deck says (plan § 5q.8 D4): the structure's
    # own view puts the box at minus the offset this deck applied.
    np.testing.assert_allclose(design.to_wire()["resolved_box"]["box_corner"],
                               -np.asarray(record["applied_offset"]), atol=1e-7)
    cell = np.asarray(record["cell"], dtype=float)
    np.testing.assert_allclose(cell, design.resolve_cell(), atol=1e-7)
    frac = np.linalg.solve(cell.T, written.T).T
    near, far = frac.min(axis=0), 1.0 - frac.max(axis=0)
    assert np.all(near > 0), near
    np.testing.assert_allclose(near, far, atol=1e-7)


def _rows(block):
    return [l.split() for l in block.strip().splitlines()
            if l.strip() and not l.lstrip().startswith("#")]


def test_a_siesta_deck_writes_the_design_coordinates_plus_the_offset(
        prepared):
    """A periodic slab on a skewed cell, authored around the origin, reaches
    the SIESTA deck as its design coordinates plus the engine offset -- one
    rigid translation, frozen atoms included, centred in the cell -- and the
    run's trajectory starts where the deck does.

    CONTRACT: `model/structure-periodicity.md` § 6.0 (the rule; the
    invariant; frozen atoms move with the rest).
    """
    dest, stage, text = prepared(_slab(),
                                                "siesta")
    block = re.search(r"%block AtomicCoordinatesAndAtomicSpecies\n(.*?)%endblock",
                      text, re.S).group(1)
    written = np.array([[float(v) for v in r[:3]] for r in _rows(block)])
    design = _design(dest)
    np.testing.assert_allclose(design.resolve_cell(), _HEX, atol=1e-9)
    _assert_placed(design, written, text)
    # The run's trajectory starts where the deck does: step 0 used to be the
    # DESIGN coordinates while the deck beside it was placed -- a jump of the
    # whole offset between step 0 and step 1.
    # prep seeds it in the attempt it opens (`01_<stage>/run-0/`)
    log = stage_file(dest, stage, ".molwatch.log").read_text()
    step0 = log.split("coordinates (Ang):", 1)[1].split("energy", 1)[0]
    np.testing.assert_allclose(
        np.array([[float(v) for v in r[1:4]] for r in _rows(step0)]),
        written, atol=1e-6)


@pytest.mark.parametrize("calculation", ["optimization", "vibration"])
def test_a_pyscf_deck_writes_the_design_coordinates_plus_the_offset(
        prepared, calculation):
    """A molecule with no cell reaches the PySCF deck -- the optimisation
    deck and the vibration deck, two spec builders -- as its design
    coordinates plus the engine offset, centred in the box its vacuum sizes.

    CONTRACT: `model/structure-periodicity.md` § 6.0 (every engine is handed
    the design coordinates plus the offset).
    """
    dest, _stage, text = prepared(_water(), "pyscf", calculation=calculation,
        template={"already_relaxed": True} if calculation == "vibration"
        else None)
    written = _written("pyscf", text)
    design = _design(dest)
    assert tuple(design.vacuum) == (5.0, 5.0, 5.0), "the vacuum reached prep"
    _assert_placed(design, written, text)


def _written(engine, text):
    """The coordinates a deck writes, in Å."""
    if engine == "siesta":
        block = re.search(r"%block AtomicCoordinatesAndAtomicSpecies\n(.*?)%endblock",
                          text, re.S).group(1)
        return np.array([[float(v) for v in r[:3]] for r in _rows(block)])
    m = re.search(r"_atom_block = '''\n(.*?)'''", text, re.S)
    if m:                                      # the optimisation deck
        return np.array([[float(v) for v in r[1:4]] for r in _rows(m.group(1))])
    # the vibration deck: ATOMS = [(element, x, y, z), ...]
    block = re.search(r"^ATOMS = (\[.*?^\])", text, re.S | re.M).group(1)
    return np.array([row[1:4] for row in ast.literal_eval(block)], dtype=float)


@pytest.mark.parametrize("engine", ["siesta", "pyscf"])
def test_an_assigned_origin_places_the_deck_at_design_minus_it(
        prepared, engine):
    """T1's assigned-origin clause (plan § 5q.4): on a typed cell with an origin
    the person assigned at P, the deck writes the design coordinates minus P --
    not the rule's centring -- and its record says the offset was stated.

    CONTRACT: `model/structure-periodicity.md` § 6.0, *A stated offset* (D1).
    """
    P = np.array([-3.0, -3.0, -3.0])
    typed, assigned = water_with_an_assigned_origin(P)
    assert not np.allclose(-P, cellmod.engine_offset(typed)), (
        "the fixture must be one the rule would place elsewhere")
    dest, _stage, text = prepared(assigned, engine)
    design = _design(dest)
    np.testing.assert_allclose(design.engine_offset, -P)    # the pair carried it
    np.testing.assert_allclose(_written(engine, text), design.positions - P,
                               atol=1e-7)
    record = extract_engine_offset(text)
    assert record["stated"] is True, record
    np.testing.assert_allclose(record["applied_offset"], -P, atol=1e-7)
    # The kinds as the structure had them (D5) -- what the Results tab reads.
    assert record["axis_kind"] == list(design.axis_kind), record
    np.testing.assert_allclose(design.to_wire()["resolved_box"]["box_corner"],
                               P, atol=1e-7)          # the viewer's box is there
    if engine == "pyscf":
        # The pair the run saves beside its geometry states the engine's
        # origin: the coordinates it lands beside are the engine's (§ 6.0,
        # every save of a run's output), and the design's -P would place them
        # a second time at the next prep.
        line = re.search(r"^_MB_SIDECAR = (.*)$", text, re.M).group(1)
        assert ast.literal_eval(line)["engine_offset"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("engine", ["siesta", "pyscf"])
def test_an_origin_that_leaves_an_atom_outside_writes_the_deck_as_set(
        prepared, engine):
    """The same box with its origin assigned at (-0.5, -1, -1): one hydrogen,
    atom 2, would land at x = -0.257 -- outside along a, every other atom
    inside and every other axis clear.  The deck is written as set; SIESTA,
    which computes in the box, is told that atom and that axis; PySCF, which
    builds the molecule in free space, is told nothing of a box it does not
    use.  The silent failure: a deck refused for a box the person set, or
    its atoms moved where the person did not put them.

    CONTRACT: `model/structure-periodicity.md` § 6.0, check 1; § 2.1 (what a
    free-space engine hears); the user, 2026-12-04: "make sure that the
    current validation, check-in, etc., they're all advisory".
    """
    _typed, assigned = water_with_an_assigned_origin([-0.5, -1.0, -1.0])
    dest, _stage, deck, said = prepared(assigned, engine, said_too=True)
    # WRITTEN AS SET: the design coordinates plus the origin the person
    # stated -- atom 2 past the face, never moved inside (§ 6.0, check 1).
    design = _design(dest)
    np.testing.assert_allclose(_written(engine, deck),
                               design.positions + cellmod.engine_offset(design),
                               atol=1e-7)
    assert _written(engine, deck)[2, 0] < 0.0, "atom 2 was moved inside"
    lines = [ln for ln in said.splitlines() if "[cell.atoms_outside]" in ln]
    if engine == "pyscf":
        assert not lines, said
        return
    assert len(lines) == 1, said
    assert re.search(r"a \(isolated\): atom index 2(?!\d)", lines[0]), lines
    assert "b (" not in lines[0] and "c (" not in lines[0], lines
    assert "every calculation keeps it" in lines[0], lines


@pytest.mark.parametrize("engine", ["siesta", "pyscf"])
def test_a_box_nothing_can_be_placed_in_is_refused_in_a_sentence(
        prepared, engine):
    """Flat water with no vacuum across its plane has a box with no volume:
    prep refuses it with the checker's own finding.

    GOAL: the PySCF spec builders place the atoms before the settings gate
    runs, and placing them in a singular box raised a bare ValueError that
    reached the person as a traceback (found by review, 2026-09-25).
    CONTRACT: `workflow.md` § 9 (a gate refuses with its reason);
    `model/structure-periodicity.md` § 6.1a (`cell.no_volume`, an error).
    """
    flat = Structure(elements=["O", "H", "H"], positions=_water().positions,
                     vacuum=(5.0, 5.0, 0.0))
    _dest, _stage, said = prepared(flat,
                                                  engine, refused=True)
    assert "[cell.no_volume]" in said, said
    assert "Traceback" not in said, said


def test_an_atom_past_a_periodic_face_is_a_warning_in_the_report(
        prepared):
    """Along a periodic vector an atom past a face is legal -- an image the
    engine wraps -- and said.

    GOAL: with the correction applied at every deck, an atom still outside
    the cell after it is something the person should see, not a silence
    (user, 2026-09-25: "we should now give warning/error when atoms are
    outside boundary for all cases").  CONTRACT: `model/structure-periodicity.md`
    § 6.0, check 1: warned along every axis, the deck written as set.
    """
    # 1.2 cells long along a, so no translation fits it -- and the atom past
    # the face sits 3 Å off the others' line, so its image meets no atom.
    wide = Structure(elements=["C", "C", "C"],
                     positions=np.array([[0.0, 1.0, 1.0], [3.0, 1.0, 1.0],
                                         [6.0, 4.0, 1.0]]),
                     cell=np.diag([5.0, 8.0, 8.0]),
                     axis_kind=("periodic", "periodic", "periodic"))
    dest, stage, _text = prepared(wide,
                                                 "siesta")
    report = stage_file(dest, stage, ".validation.txt").read_text()
    assert "[cell.beyond_periodic_face]" in report, report
    assert "along a, which is periodic" in report, report
    # The prep's subject states the engine's origin 0, and no origin put
    # these atoms past the face: the molecule is longer than its cell.
    assert "[cell.origin_past_periodic_face]" not in report, report


def test_an_origin_that_puts_an_atom_past_a_periodic_face_is_said_in_the_report(
        prepared):
    """Water in a typed periodic 10 Å cell, its origin assigned at
    (-0.5, -1, -1): hydrogen 2 lands at x = -0.257, past the face along a,
    though the molecule fits the cell.  The deck's report names that atom and
    says the origin is the structure's, its way on Automatic -- the deck
    written as set.  THE SILENT FAILURE (the user, 2026-12-09: "i set a manual
    origin when i selected the corner atom ... i did not see the warning and
    i thought the run would correct it"): the report calls it a crystal's
    legal crossing, and the person believes the run centres the atoms.

    CONTRACT: `model/structure-periodicity.md` § 6.0, *A stated offset* and
    check 1, and its findings table (`cell.origin_past_periodic_face`).
    """
    _typed, assigned = water_with_an_assigned_origin(
        [-0.5, -1.0, -1.0], axis_kind=("periodic",) * 3)
    dest, stage, _text = prepared(assigned, "siesta")
    report = stage_file(dest, stage, ".validation.txt").read_text()
    lines = [ln for ln in report.splitlines()
             if "[cell.origin_past_periodic_face]" in ln]
    assert len(lines) == 1, report
    assert re.search(r"a \(periodic\): atom index 2(?!\d)", lines[0]), lines
    # Whose origin it can be, that every calculation keeps it, and its way
    # back (§ 6.0, *A stated offset*, *Every stated origin is kept*).
    assert "every calculation keeps it" in lines[0], lines
    assert "Automatic" in lines[0], lines
    assert "[cell.beyond_periodic_face]" not in report, report


def test_a_crystal_that_fills_its_cell_is_not_called_tight(
        prepared):
    """A periodic structure fills its cell by construction, and its report
    does not call the cell tight.

    GOAL: every rung of the 2026-09-25 transport ladder was told "cell is
    suspiciously tight; expect image-image interactions" -- the bulk gold lead
    at 1.45, the junction at 1.03 -- because the volume ratio was taken over
    all three axes.  CONTRACT: `model/structure-periodicity.md` § 2 (images
    across a periodic or transport axis are intended; only an isolated axis is
    measured).
    """
    dest, stage, _text = prepared(_slab(), "siesta")
    report = stage_file(dest, stage, ".validation.txt").read_text()
    assert "[cell.volume]" not in report, report


def _engine_frame():
    """Water inside a typed 10 Å box, OFF its centre, stating the engine's
    origin -- coordinates read back from a run (`Structure.in_engine_box`): every
    atom already inside, so the engine's frame is placeable as it stands, and
    the rule would centre it elsewhere."""
    return Structure(elements=["O", "H", "H"],
                     positions=_water().positions + np.array([3.0, 3.0, 3.0]),
                     cell=np.eye(3) * 10.0, axis_kind=("isolated",) * 3,
                     engine_offset=[0.0, 0.0, 0.0], offset_by="engine")


@pytest.mark.parametrize("calculation, said", [
    ("optimization", {}),
    ("vibration", {}),
    ("vibration", {"template": {"already_relaxed": True}}),
])
def test_an_engines_origin_is_kept_in_a_new_calculation(
        prepared, calculation, said):
    """A structure whose stated origin is the engine's -- coordinates read
    back from a run -- enters a new calculation in that frame, whatever the
    calculation: its deck applies no shift, and its record says the offset
    was stated.  Read from the deck's own ENGINE-OFFSET record.

    THE SILENT FAILURE (the user, 2026-12-10: "when it conflicts/impacts
    calculation in any steps this should be provided as a warning at that
    step instead of being changed without any user interference"): the
    run's coordinates moved, between one calculation and the next, by a
    rigid shift nobody asked for.

    CONTRACT: `model/structure-periodicity.md` § 6.0, *Every stated origin
    is kept*.
    """
    struct = _engine_frame()
    rule = cellmod.engine_offset(struct.replace(engine_offset=None))
    assert np.linalg.norm(rule) > 1.0, "the fixture must be one the rule moves"
    _dest, _stage, text = prepared(struct, "siesta", calculation=calculation,
                                   **said)
    record = extract_engine_offset(text)
    assert record["stated"] is True, record
    np.testing.assert_allclose(record["applied_offset"], np.zeros(3),
                               atol=1e-7)


def test_an_engines_origin_that_leaves_an_atom_outside_is_said_at_that_step(
        prepared):
    """Water read back from a run in a typed 10 Å box, in the engine's
    frame, with hydrogen 2 at x = -0.257 -- outside along a.  The new
    calculation's deck is written as set, and prep says, at that step, which
    atom is outside and that every calculation keeps the origin.  THE SILENT
    FAILURE: the atom moved inside where nobody asked, or left outside where
    nobody is told.

    CONTRACT: `model/structure-periodicity.md` § 6.0, *Every stated origin
    is kept*, and check 1.
    """
    struct = Structure(elements=["O", "H", "H"],
                       positions=_water().positions + np.array([0.5, 1.0, 1.0]),
                       cell=np.eye(3) * 10.0, axis_kind=("isolated",) * 3,
                       engine_offset=[0.0, 0.0, 0.0], offset_by="engine")
    _dest, _stage, deck, said = prepared(struct, "siesta", said_too=True)
    assert _written("siesta", deck)[2, 0] < 0.0, "atom 2 was moved inside"
    lines = [ln for ln in said.splitlines() if "[cell.atoms_outside]" in ln]
    assert len(lines) == 1, said
    assert re.search(r"a \(isolated\): atom index 2(?!\d)", lines[0]), lines
    assert "every calculation keeps it" in lines[0], lines


def test_a_junction_cited_in_an_engines_frame_is_kept_in_its_decks(
        tmp_path, monkeypatch):
    """A transport junction cited as a pair that states the engine's origin
    -- a relaxed junction saved with its run's frame -- enters the
    calculation in that frame: every deck of the junction applies no shift
    and records the offset as stated.  Read from each deck's own
    ENGINE-OFFSET record, the junction's decks known by its cell.  THE
    SILENT FAILURE: the junction re-centred between its relaxation and its
    transport calculation, nobody told.

    CONTRACT: `model/structure-periodicity.md` § 6.0, *Every stated origin
    is kept* ("a transport junction is composed from its citation as
    cited"); `engines/transport.md`, *Where the box and the atoms come
    from*.
    """
    from support.junction import bridged_chain
    from support.road import described, prep_groups, road_structure, road_tree
    junction = road_structure(
        {**bridged_chain(), "info": {"calculation": {"contract": {}}}}
    ).replace(engine_offset=np.zeros(3), offset_by="engine")
    rule = cellmod.engine_offset(junction.replace(engine_offset=None))
    assert np.linalg.norm(rule) > 0.1, "the fixture must be one the rule moves"
    tree = road_tree(tmp_path, monkeypatch, structure=junction)
    calc = described(tree, calculation="transport", name="T")
    prep_groups(calc, 1)
    records = [extract_engine_offset(deck.read_text())
               for deck in sorted(calc.rglob("*.fdf"))]
    of_the_junction = [r for r in records
                       if r and np.allclose(r["cell"], junction.cell)]
    assert of_the_junction, "no deck of the junction was prepared"
    for record in of_the_junction:
        assert record["stated"] is True, record
        np.testing.assert_allclose(record["applied_offset"], np.zeros(3),
                                   atol=1e-7)


#: Two H2 molecules in a cell no bounding box would give, the road's.
_IN_A_STATED_BOX = {"elements": ["H"] * 4,
                    "positions": [[5.0, 5.0, 5.0], [5.0, 5.0, 5.74],
                                  [8.0, 6.0, 5.0], [8.0, 6.0, 5.74]],
                    "cell": [12.5, 13.5, 14.5]}


def test_a_runs_view_states_the_box_its_engine_had(tmp_path, monkeypatch):
    """Coordinates read back from a run are the engine's own frame: the run
    door's view (`runs.view_of`) states the cell its deck placed the atoms
    in, the axis kinds the deck recorded, and the engine's origin, `0`,
    recorded as the engine's -- every door that builds from a run asks it
    (the trajectory page's frame 0, the steps door, a transport citation,
    `xv2xyz`).

    CONTRACT: `model/structure-periodicity.md` § 6.0 (*coordinates that
    came from an engine*); `model/structure.md` § 0.1, the one rule
    `Structure.in_engine_box`.

    MUTATION THIS MUST FAIL AGAINST: the run's view leaving the engine's
    origin out, or recording it as the person's -- the Results tab would
    then draw the box a whole offset away from the atoms the engine had in
    it."""
    from support.road import described, jobset, road_tree
    from molbuilder.jobset.materialize import latest_attempt
    from molbuilder.jobset.naming import stage_home
    from molbuilder.runs import run_of, view_of
    from molbuilder.task import of as task_of
    bundle = described(road_tree(tmp_path, monkeypatch, _IN_A_STATED_BOX),
                       name="H4")
    r = jobset("prep", "task", "--group", "1", "--bundle", bundle,
               "--target", "this")
    assert r.exit_code == 0, r.output
    run = run_of(latest_attempt(
        stage_home(bundle, task_of(bundle), "coarse").dir))
    record = extract_engine_offset(stage_file(bundle, "coarse", ".fdf")
                                   .read_text())
    read = view_of(run).structure(_IN_A_STATED_BOX["elements"],
                                  _IN_A_STATED_BOX["positions"])
    np.testing.assert_allclose(read.cell, np.diag(_IN_A_STATED_BOX["cell"]),
                               atol=1e-9)
    assert list(read.axis_kind) == list(record["axis_kind"]), (
        read.axis_kind, record)
    np.testing.assert_allclose(read.engine_offset, np.zeros(3), atol=1e-12)
    assert read.offset_by == "engine", read.offset_by
