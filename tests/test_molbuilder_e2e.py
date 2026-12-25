"""/molbuilder end-to-end — the contract's promise, driven the way a user drives it.

**A test may not reach past the seal, and this is why.**  `web/molview.md` § 4
exports ``mount``, ``formula``, ``toDisplay`` and ``fromDisplay`` and nothing
else; § 5.6 says a viewer belongs to whoever mounted it and there is no
registry.  A test that reaches the model is asserting on a thing the page's own
controls do not use — so it can pass while every control is dead.

So every assertion below is on what a person sees on the page, or on what
the server answered the page for the person's act -- the structure an op's
door sent back, the lattice a measurement read: never on the model behind
the seal.  The walk is the tab's own: a file loads, and a second one is added
(`web/tabs.md` § 2; molview § 6.6, § 6.7); the cell reads alike on both
surfaces and changes through its one door (molview § 9.3;
`model/structure-periodicity.md` § 7); an edit lays down its own point and
Retract steps back (molview § 1.1, § 11.2, § 11.2a); the structure is saved
to the project (`tabs.md` § 6); the header names what the canvas holds, and
a build's findings go at the first change to it (`tabs.md` § 2).

WHAT IS DELIBERATELY NOT HERE
-----------------------------
Coverage NOT reproduced here, recorded so its
absence is a known hole rather than a silent one: the transform sub-tab's
translate and centre, the by-residue and by-label filters' selections,
the readout's measuring lines (`test_molview_mount.py`'s), the
DNA/RNA/peptide generators and the findings those panels draw
(`science/validation.md` § 4.1 R5), and the narrow-viewport layout.  Each
needs writing from the contract the same way.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest


from support.pages import where_and_name_answered
from support.sidebar import WAIT_MS, walk_to


# --------------------------------------------------------------------- #
#  Fixtures                                                             #
# --------------------------------------------------------------------- #

@pytest.fixture
def labelled_xyz(isolated_projects_root):
    """A structure WITH its sidecar — the pair a project file really is.

    The label matters: it is carried only by the ``.molstruct.json``, so a load
    that shows it proves the server read the pair and the labels survived into
    the panel.  A bare .xyz would pass a weaker test.
    """
    import numpy as np
    from molbuilder.structure import Structure
    from molbuilder.workingcopy_structure import StructureCodec

    struct = Structure(
        elements=["O", "H", "H"],
        positions=np.array([
            [0.000, 0.000, 0.000],
            [0.957, 0.000, 0.000],
            [-0.239, 0.927, 0.000],
        ]),
        regions={"SOLVENT": [0, 1, 2]},
    )
    xyz = isolated_projects_root.resolve() / "water.xyz"
    # WRITTEN BY THE CODEC THAT OWNS THE PAIR, not hand-authored JSON.  A sidecar
    # assembled by hand is missing the schema fields the load door checks (it
    # answers 400), and hand-authoring one here would also be the test asserting
    # against a schema it invented rather than the one the app writes.
    StructureCodec().write(struct, xyz)
    return xyz


# --------------------------------------------------------------------- #
#  Helpers — the page's OWN controls, nothing else                      #
# --------------------------------------------------------------------- #

#: The card MolView builds into the tab's empty host (§ 8: one call builds it).
_CARD = "#molview-host .molviewer-card"
#: "N of M selected" — the panel's own line, and the only atom count on screen.
_COUNT = "#molview-host .molviewer-selection-count"


def _open(page, base_url):
    """Open /molbuilder and wait for the card MolView mounts.

    Waiting on the CARD, not on a global: the contract's promise is that one
    ``mount`` call builds the whole thing (§ 8), so the card appearing IS the
    page having a viewer.  There is nothing else to ask, by design.
    """
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{base_url}/molbuilder")
    page.wait_for_selector(_CARD, timeout=WAIT_MS)
    page.wait_for_selector(f"{_CARD} canvas", timeout=WAIT_MS)
    return errors


def _load(page, path: Path, answer=None):
    """Pick the file in the sidebar, then press Load -- one of the two ways a
    person loads a file; a double-click on its row is the other, the same
    action (`tabs.md` § 2).

    Picking is browsing; loading is a separate intent that can discard unsaved
    work, which is why the tab makes it two acts (tabs.md).  With a structure
    open, Load asks whether to add the file to the view or clear the view
    (tabs.md § 2, user 2026-10-09): ``answer`` is ``"add"`` -- Enter, the
    focused default -- or ``"clear"``.
    """
    walk_to(page, path)
    btn = page.locator("#load-candidate-btn")
    btn.wait_for(state="visible", timeout=WAIT_MS)
    page.wait_for_function(
        "() => !document.getElementById('load-candidate-btn').disabled",
        timeout=WAIT_MS)
    before = _atom_count_or_zero(page)
    btn.click()
    if answer is not None:
        asked = page.locator("dialog.molbuilder-warning-modal[open]")
        asked.wait_for(state="visible", timeout=WAIT_MS)
        assert ("add the structure to the existing view or clear the current "
                "view") in asked.inner_text(), asked.inner_text()
        if answer == "add":
            page.keyboard.press("Enter")
        else:
            asked.locator("[data-action='discard']").click()
    # WAIT FOR THE CHANGE, not for a pattern the PREVIOUS state already
    # satisfies.
    page.wait_for_function(
        "(n) => { const t = document.querySelector("
        "  '.molviewer-selection-count')?.textContent || '';"
        "  const m = /\\d+ of (\\d+) selected/.exec(t);"
        "  return !!m && Number(m[1]) !== n; }",
        arg=before, timeout=WAIT_MS)


def _atom_count_or_zero(page) -> int:
    """The count, or 0 when nothing is open yet."""
    try:
        return _atom_count(page)
    except Exception:
        return 0


def _atom_count(page) -> int:
    text = page.locator(_COUNT).inner_text()
    return int(text.split(" of ")[1].split()[0])


def _pick_atom(page, one_based: int):
    """Tick an atom's box in the panel — what a user does to select one."""
    page.locator(f"{_CARD} input[aria-label='Select atom #{one_based}']").click()


def _clear_ruler(page):
    """The ruler's own Clear — *"the selection is not touched"*.

    A separate control from the selection's, because they are separate tracks
    (`molview.md` § 11.6).  The Cell page's gestures read the RULER, so a test
    re-picking a pair must clear THAT one; clearing the selection instead
    leaves the ruler holding the old picks and the second pair never forms.
    """
    page.locator(f"{_CARD} .molviewer-measure-clear").click()


@pytest.fixture
def two_files(isolated_projects_root):
    """Two DIFFERENT structures, each a real pair, SHARING one label name.

    The shared name is the point: `Structure.concat` unions labels by name, so
    two fragments both called ``FRAG`` would end up one region and stop being
    separately selectable.  The incoming one is numbered instead, and that is
    visible on the rows.
    """
    import numpy as np
    from molbuilder.structure import Structure
    from molbuilder.workingcopy_structure import StructureCodec

    made = []
    for name, elements, xs in (
        ("water", ["O", "H", "H"], [0.0, 0.957, -0.239]),
        ("pair",  ["N", "N"],      [10.0, 11.1]),
    ):
        struct = Structure(
            elements=elements,
            positions=np.array([[x, 0.0, 0.0] for x in xs]),
            regions={"FRAG": list(range(len(elements)))},
        )
        path = isolated_projects_root.resolve() / f"{name}.xyz"
        StructureCodec().write(struct, path)
        made.append(path)
    return made


# --------------------------------------------------------------------- #
#  Loading ADDS to what is open (user, 2026-09-07)                      #
# --------------------------------------------------------------------- #

def test_a_second_load_adds_to_the_first_instead_of_replacing_it(
        page, app_at, two_files):
    """*"the load from project or other generators should by default ADD their
    results into the molview structure instead of clear the existing one ...
    such that we can keep adding content into the same editing session"*
    (user, 2026-09-07).

    Driven the way a person drives it: pick, Load, pick, Load.  `tabs.md` § 2:
    *"With a structure open, it is ADDED"*, and the merge numbers *"a label the
    canvas already has"* (`model/structure.md` § 2.2b).  So the rows, read
    whole, are the canvas's three atoms under FRAG and the incoming two under
    FRAG2 -- the sum, with the first fragment still identifiable and the
    second not merged into it.

    THE SILENT FAILURES: a replace (two rows), and the incoming label merged
    into the canvas's (five rows of FRAG, the fragments no longer separable).
    """
    water, pair = two_files
    errors = _open(page, app_at)
    _load(page, water)
    _load(page, pair, answer="add")

    # WHICH ATOMS ARE THERE, not how many: each row's labels, as whole names,
    # so FRAG cannot pass as a part of FRAG2.
    rows = page.eval_on_selector_all(
        f"{_CARD} .molviewer-atoms-table tr",
        "rows => rows.map((r) => [...r.querySelectorAll("
        "  '.molviewer-atoms-column-labels .molviewer-selection-tag > span')]"
        "  .map((s) => s.textContent))")
    assert rows == [["FRAG"]] * 3 + [["FRAG2"]] * 2, (
        "the canvas's three atoms keep FRAG and the incoming two arrive as "
        f"FRAG2: {rows}")
    assert not errors, errors


def test_the_status_line_says_a_load_was_added(
        page, app_at, two_files):
    """The line distinguishes the two things a Load can do, because they are
    different: the first put a structure on an empty canvas, the second added
    to one that was not.

    `web/molview.md` § 6.7: *"Loaded wire.xyz" ... are the tab's to say* --
    the tab did the operation, so the tab reports it; `tabs.md` § 2 makes the
    second Load an ADD.  THE SILENT FAILURE: an add reported as a load, which
    reads as the file having replaced what was open.
    """
    water, pair = two_files
    _open(page, app_at)
    _load(page, water)
    assert page.locator("#status").inner_text() == "Loaded water.xyz — 3 atoms."

    # WHAT THE ADD DID: the atoms it put there, never the canvas's count after
    # it, nor the added piece's own box -- the canvas's is the viewer's
    # (tabs.md § 2).
    _load(page, pair, answer="add")
    assert page.locator("#status").inner_text() == "Added pair.xyz — 2 atoms."


def test_a_file_loaded_is_the_saves_target(page, app_at, two_files):
    """`tabs.md` § 6: the save readout names the file the view was last
    written as -- before any save, the one loaded -- never *Not saved yet*
    over a structure read from a file.  The silent failure (F12's review,
    MB-D3): *Not saved yet* for water.xyz loaded unchanged, and never
    *Unsaved* after an edit."""
    water, _pair = two_files
    _open(page, app_at)
    _load(page, water)
    page.wait_for_function(
        "(want) => (document.getElementById('save-readout') || {})"
        "  .textContent === want", arg=f"Target: {water.name}",
        timeout=WAIT_MS)


def test_one_frame_of_a_file_of_several_is_no_files(
        page, app_at, isolated_projects_root):
    """`tabs.md` § 6: one frame taken from a file of several is a structure
    no file was ever written as -- the save readout says *Not saved yet*,
    and a save names no file to write it over.  The silent failure (F12's
    review of fix 5's first version): *Target: relax.xyz* over frame 1 of a frame
    set, a save offering to replace the whole set with one frame.  The
    frame set written by the codec, as every frame set is
    (`support.road.structure_saved` writes the transport kind's, with a
    bridge)."""
    import numpy as np
    from molbuilder.structure import Structure
    from molbuilder.workingcopy_structure import StructureCodec
    water = Structure(elements=["O", "H", "H"],
                      positions=np.array([[0.0, 0.0, 0.0], [0.957, 0.0, 0.0],
                                          [-0.239, 0.927, 0.0]]))
    step = np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    relax = StructureCodec().write(
        water.with_frames([water.positions + k * step for k in range(3)]),
        isolated_projects_root.resolve() / "relax.xyz")
    _open(page, app_at)
    walk_to(page, relax)
    page.wait_for_function(
        "() => !document.getElementById('load-candidate-btn').disabled",
        timeout=WAIT_MS)
    page.locator("#load-candidate-btn").click()
    page.get_by_role("button", name="Load", exact=True).click()
    page.wait_for_function(
        "() => (document.getElementById('save-readout') || {})"
        "  .textContent === 'Not saved yet'", timeout=WAIT_MS)


def test_a_load_whose_add_fails_says_why(page, app_at, two_files):
    """`ui-contract.md` § 12: a failed answer is said, never nothing -- the
    second Load's add meets a lost connection (the browser's own network
    refusing the add's one request: a connection cannot be lost on cue
    otherwise), and the status line says the file was not loaded and why;
    the canvas keeps what it held.  The silent failure (F12's review, MB-D2):
    nothing on screen, the line keeping *Loaded water.xyz*, the error an
    unhandled rejection."""
    water, pair = two_files
    errors = _open(page, app_at)
    _load(page, water)
    held = _atom_count_or_zero(page)
    page.route("**/api/modify/append", lambda route: route.abort())
    walk_to(page, pair)
    page.wait_for_function(
        "() => !document.getElementById('load-candidate-btn').disabled",
        timeout=WAIT_MS)
    page.locator("#load-candidate-btn").click()
    page.locator("dialog.molbuilder-warning-modal[open]").wait_for(
        state="visible", timeout=WAIT_MS)
    page.keyboard.press("Enter")
    page.wait_for_function(
        "(name) => (document.getElementById('status') || {})"
        "  .textContent?.includes(name + ' was not loaded')",
        arg=pair.name, timeout=WAIT_MS)
    assert _atom_count_or_zero(page) == held
    assert not errors, errors


def test_start_empty_then_load_is_how_you_replace(
        page, app_at, two_files):
    """After *Clear structure*, a Load installs the file without asking, and
    the canvas holds the file alone.

    `web/molview.md` § 6.7a: *Clear* is the start-empty operation -- nothing
    is loaded, and the sequence starts again; `tabs.md` § 2: *"With nothing
    open the file is installed and nothing is asked."*

    THE SILENT FAILURES: Clear leaving atoms behind for the next Load to add
    to (5, not 2); and the add-or-clear question put on an empty canvas --
    ``_load`` with no answer then waits on a count that never changes.
    """
    water, pair = two_files
    _open(page, app_at)
    _load(page, water)
    assert _atom_count(page) == 3

    # The confirm is the app's own modal, not window.confirm (viewer.js).
    page.locator("#clear-apply").click()
    page.locator("button:has-text('Clear structure')").last.click()
    page.wait_for_function(
        "() => (document.getElementById('edit-status')?.textContent || '')"
        ".includes('Cleared')", timeout=WAIT_MS)

    _load(page, pair)
    assert _atom_count(page) == 2, (
        "loading after Clear structure did not replace -- it added to a canvas "
        "that should have been empty")


def test_a_second_load_answered_clear_replaces_the_view(
        page, app_at, two_files):
    """The Load button's question answered *Clear current view*: the file
    replaces what was open (user, 2026-10-09; tabs.md § 2)."""
    water, pair = two_files
    _open(page, app_at)
    _load(page, water)
    _load(page, pair, answer="clear")
    assert _atom_count(page) == 2, (
        "answered clear, the load added to the open structure")


def test_each_append_is_a_point_the_timeline_can_come_back_to(
        page, app_at, two_files):
    """*"all operation should automatically call state save timeline api, such
    that the user always can retract back"* (user, 2026-09-07).

    An append is *"an edit like any other, a point on the timeline"*
    (`tabs.md` § 2), and every edit lays down a point of its own
    (`web/molview.md` § 1.1, § 11.2).  Retract therefore steps back exactly ONE
    load -- with Save state never pressed.
    """
    water, pair = two_files
    _open(page, app_at)
    _load(page, water)
    _load(page, pair, answer="add")
    assert _atom_count(page) == 5

    page.locator("#undo-op").click()
    page.wait_for_function(
        "() => /\\d+ of 3 selected/.test("
        "  document.querySelector('.molviewer-selection-count')?.textContent || '')",
        timeout=WAIT_MS)
    assert _atom_count(page) == 3, (
        "Retract did not step back exactly one load")


# --------------------------------------------------------------------- #
#  A file loads, and says so (tabs.md § 2; molview § 6.6, § 6.7)         #
# --------------------------------------------------------------------- #

def _offered(page, select: str) -> list[str]:
    """The names a label chooser offers, in order: its options' values,
    without the chooser's own empty entry (*+ new label…* / *Choose a
    label…*, value "")."""
    return page.eval_on_selector_all(
        f"{select} option", "os => os.map((o) => o.value).filter((v) => v)")


def test_loading_a_project_file_shows_its_atoms_and_its_labels(
        page, app_at, labelled_xyz):
    """The atoms are drawn AND the sidecar's label reaches the panel -- and
    both label choosers offer the one list.

    The label is the part worth asserting: it lives only in the
    ``.molstruct.json``, so seeing ``SOLVENT`` on the rows proves the server
    read the pair and that ``installMolecule`` installed the whole thing in one
    write.  Loading is what failed on every tab with *"installMolecule
    unavailable"* when the load door looked its viewer up by name.

    THE LABEL PALETTE (`web/molview.md` § 6.6, *Where a label can be chosen*;
    2.65.0): *"The offered names first — the kind's labels in its table's
    order, then MolView's own, then the held labels (`offeredLabels`); then
    whatever the loaded structure carries that is not already among them; and
    a name appears once"* -- the kind's and the held ones arriving with the
    structure (the answer's ``labels``: `kind_table.labels`, then the
    structure model's held labels), MolView's own `interface` between them.
    The Assign chooser and a
    `by label` row *"both read the one list"*, and *"until a person picks a
    name, the Assign chooser shows the first one offered"*.

    THE SILENT FAILURES: the kind's labels not reaching the page (every chip
    in one neutral colour, the leads typed by hand), the two controls
    disagreeing about what exists, and a default picked for the person.
    """
    _open(page, app_at)
    _load(page, labelled_xyz)
    assert _atom_count(page) == 3
    assert "SOLVENT" in page.locator(f"{_CARD}").inner_text()

    from molbuilder.kind_table import labels
    from molbuilder.structure import FROZEN_FOR_SPECTRUM_LABEL, FROZEN_LABEL
    want: list[str] = []
    for name in ([name for name, _about in labels()]
                 + ["interface", FROZEN_LABEL, FROZEN_FOR_SPECTRUM_LABEL,
                    "SOLVENT"]):
        if name not in want:
            want.append(name)
    chooser = f"{_CARD} .molviewer-selection-assign-select"
    page.wait_for_function(
        "(sel) => [...document.querySelectorAll(sel + ' option')]"
        "  .some((o) => o.value === 'SOLVENT')",
        arg=chooser, timeout=WAIT_MS)
    assert _offered(page, chooser) == want, _offered(page, chooser)
    assert page.locator(chooser).input_value() == want[0], (
        "the Assign chooser does not show the head of the list while nobody "
        "has picked a name")

    page.locator(f"{_CARD} .molviewer-selection-mode-option",
                 has_text="Filter").click()
    page.locator(f"{_CARD} .molviewer-selection-add-filter-row").click()
    page.locator(f"{_CARD} .molviewer-filter-row .molviewer-filter-kind"
                 ).first.select_option("by_label")
    by_label = f"{_CARD} .molviewer-filter-row select.molviewer-filter-text"
    page.wait_for_selector(by_label, timeout=WAIT_MS)
    assert _offered(page, by_label) == want, _offered(page, by_label)


def _build_smiles(page, smiles: str) -> dict:
    """Build ``smiles`` from the SMILES panel, as a person does, and answer
    the build's answer as the page received it."""
    page.locator(".modify-init-tab", has_text=re.compile("SMILES", re.I)
                 ).click()
    page.fill("#smiles-input", smiles)
    with page.expect_response("**/api/build/molecule") as built:
        page.locator("#smiles-generate-btn").click()
    return built.value.json()


def test_the_header_names_what_the_canvas_holds_and_the_init_line_starts_empty(
        page, app_at):
    """After a SMILES build the Init card still said *No structure loaded.*
    beside the molecule on the canvas (`tabs.md` § 2, *Two lines head the
    workbench*): the header names what the canvas holds -- *no structure
    loaded* while it holds no atoms -- and the Init card's line says only what
    an action of its own did, a build reporting on its panel's line."""
    _open(page, app_at)
    header = page.locator("#title-readout")
    assert header.inner_text() == "no structure loaded", (
        "the header does not say the canvas holds nothing before anything "
        f"landed: {header.inner_text()!r}")
    _build_smiles(page, "O")
    page.wait_for_function(
        "() => /of 3 selected/.test(document.querySelector("
        "  '.molviewer-selection-count')?.textContent || '')",
        timeout=WAIT_MS)
    page.wait_for_function(
        "() => /H2O/.test(document.getElementById('title-readout').textContent)",
        timeout=WAIT_MS)
    assert "no structure loaded" not in header.inner_text(), header.inner_text()
    assert page.locator("#status").inner_text() == "", (
        "the Init card's line says something about the canvas after a build: "
        f"{page.locator('#status').inner_text()!r}")


def test_a_builds_findings_go_at_the_first_change_to_the_canvas(page, app_at):
    """A build's findings stayed under its panel after the structure changed
    -- the overlap and *No vacuum set …* still said once a vacuum was applied
    (`tabs.md` § 2, the build panel's answer).  The panel draws what the build
    found -- its answer's notices but the structure's conditions, which the
    viewer draws -- and they stay while the person only looks (another tab
    opened) and go at the next change to the canvas.  Two benzenes from one
    SMILES overlap where the embedding put them; the build's own finding is
    the overlap (`build.molecules_overlap`), the rest of its answer the
    structure's conditions."""
    from support.findings import assert_every_finding_drawn
    _open(page, app_at)
    body = _build_smiles(page, "c1ccccc1.c1ccccc1")
    page.wait_for_function(
        "() => /of 24 selected/.test(document.querySelector("
        "  '.molviewer-selection-count')?.textContent || '')",
        timeout=WAIT_MS)
    found = [n for n in body.get("notices") or []
             if n["where"] == "build.molecules_overlap"]
    assert len(found) == 1, (
        f"the two benzenes' build did not find them overlapping: {body}")
    # The panel draws the build's own finding and nothing of the structure's.
    assert_every_finding_drawn(page, ["#smiles-findings"], found)

    page.locator("#optab-btn-cell").click()
    page.wait_for_selector("#pv-vac-a", state="visible", timeout=WAIT_MS)
    # Opening a tab changes nothing on the canvas: the finding stays.
    assert_every_finding_drawn(page, ["#smiles-findings"], found)
    before = page.locator(f"{_CARD} .molviewer-cell-readout").inner_text()
    for box in ("#pv-vac-a", "#pv-vac-b", "#pv-vac-c"):
        page.fill(box, "5")
    page.locator("#pv-apply").click()
    page.wait_for_function(
        "(prev) => (document.querySelector("
        "  '.molviewer-cell-readout')?.innerText || '') !== prev",
        arg=before, timeout=WAIT_MS)
    assert_every_finding_drawn(page, ["#smiles-findings"], [])


def test_the_loader_readout_tells_picked_from_loaded(
        page, app_at, labelled_xyz):
    """Selected (chosen in the sidebar) and Loaded (on the canvas) look
    different.

    The page keeps this note itself: the viewer tracks contents, not files
    (§ 6.7).  It used to ask the selection snapshot for ``sourceFile`` — a key
    no snapshot has ever carried — so the readout said the file was only
    picked (*Picked*, then; *Selected* now) with that very file on screen.

    Loading the same file again is a real action — it is how you throw your
    edits away and go back to what is on disk (user: *"why do we have this
    guard of not allowing to pick the same file again?"*).
    """
    _open(page, app_at)
    walk_to(page, labelled_xyz)
    page.wait_for_function(
        "() => /^Selected:/.test("
        "  document.getElementById('load-candidate-readout').textContent)",
        timeout=WAIT_MS)
    page.locator("#load-candidate-btn").click()
    page.wait_for_function(
        "() => /^Loaded:/.test("
        "  document.getElementById('load-candidate-readout').textContent)",
        timeout=WAIT_MS)
    assert not page.locator("#load-candidate-btn").is_disabled(), (
        "loading the same file again is how you discard your edits and go "
        "back to what is on disk -- the button must stay live")


# --------------------------------------------------------------------- #
#  The cell reads as the data says, on both surfaces                     #
#  (molview § 9.3; structure-periodicity.md § 7)                         #
# --------------------------------------------------------------------- #

def _cell_row(page, label: str) -> str:
    """MolView's Cell-page row named ``label``, as it reads."""
    return page.locator(
        f"{_CARD} .molviewer-cell-readout dt:text-is('{label}') + dd"
    ).inner_text()


def test_the_cell_reads_the_same_on_both_surfaces(
        page, app_at, labelled_xyz):
    """MolView's Cell page and the tab's Cell editor agree, and "(default)"
    marks a value the structure did not state.

    Derived-versus-explicit is a fact in the DATA — the server sends
    ``resolved_*`` beside the raw fields and neither surface computes it (§ 6.2).
    The editor used to call a ``{value, isDefault}`` family of which three names
    were on no MolView surface at all, each behind a feature guard, so every row
    rendered "(default)" whatever the structure said.  Two surfaces disagreeing
    about whether a structure has a cell is the bug the one server-side resolver
    exists to prevent.

    Read row by row: MolView's Vacuum row is *"a default when the structure
    states none"* (molview § 9.3's table) -- and its Origin and Axes rows are
    defaults for this water too, so the whole readout carrying "(default)"
    somewhere says nothing about the vacuum.
    """
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.locator("#optab-btn-cell").click()
    page.wait_for_selector("#pv-vac-a", state="visible", timeout=WAIT_MS)

    # This structure states no vacuum, so the tab's vacuum row is marked
    # derived...
    assert "default" in page.locator("#pv-vac-tag").inner_text().lower()
    # ...and MolView's own Vacuum row says the same about it.
    row = _cell_row(page, "Vacuum")
    assert "(default)" in row, row


def test_committing_a_vacuum_changes_the_box_and_drops_the_default_mark(
        page, app_at, labelled_xyz):
    """A cell edit goes through the ONE cell door and the answer is displayed.

    ``commitPeriodicityOp`` is the only way the cell changes (§ 6.2): the server
    decides what the box becomes and MolView stores what comes back,
    interpreting none of it.  Once the vacuum is stated it is no longer derived,
    so the "(default)" mark must come OFF that row on both surfaces — that is
    the whole derived-vs-explicit contract, visible — and MolView's Vacuum row
    reads the gap that was committed, per axis (molview § 9.3).
    """
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.locator("#optab-btn-cell").click()
    page.wait_for_selector("#pv-vac-a", state="visible", timeout=WAIT_MS)
    before = page.locator(f"{_CARD} .molviewer-cell-readout").inner_text()

    for box in ("#pv-vac-a", "#pv-vac-b", "#pv-vac-c"):
        page.fill(box, "5")
    # ONE COMMIT for the whole cell (§ 6.2).
    page.locator("#pv-apply").click()

    page.wait_for_function(
        "(prev) => (document.querySelector("
        "  '.molviewer-cell-readout')?.innerText || '') !== prev",
        arg=before, timeout=WAIT_MS)
    assert "default" not in page.locator("#pv-vac-tag").inner_text().lower(), \
        "a vacuum the user typed is explicit, and must stop reading as derived"
    row = _cell_row(page, "Vacuum")
    assert "(default)" not in row, (
        f"MolView's Vacuum row still reads as derived after the commit: {row}")
    assert [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", row)] \
        == [5.0, 5.0, 5.0], f"MolView's Vacuum row is not the gap committed: {row}"


# --------------------------------------------------------------------- #
#  structure-periodicity.md § 7 — a cell value taken off the structure  #
# --------------------------------------------------------------------- #

def _cell_explicit(page):
    """Choose the EXPLICIT regime, which is what shows the 3x3 and the origin.

    The panel asks WHICH BOX first and then shows that regime's fields (user,
    2026-09-07).
    """
    page.locator('input[name="pv-regime"][value="explicit"]').check()
    page.wait_for_selector("#pv-cell-grid input", state="visible",
                           timeout=WAIT_MS)


def _cell_boxes(page):
    return [page.locator("#pv-cell-grid input").nth(i).input_value()
            for i in range(9)]


def _clear_selection(page):
    page.locator(f"{_CARD} .molviewer-selection-clear-btn").click()


def test_two_picked_atoms_become_a_lattice_vector_and_commit_nothing(
        page, app_at, labelled_xyz):
    """§ 7: *Use picked atoms* beside the axis chooser writes `second − first` into
    that row — and STAGES it.

    Both halves matter.  The vector is checkable (water's O→H is 0.957 Å along
    x), and the staging is what keeps the group's own Update the only commit:
    a gesture that committed would be a second door for the gate to stand in
    front of, and the user would never see what was about to be sent.
    """
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.locator("#optab-btn-cell").click()
    _cell_explicit(page)
    mirror_before = page.locator(f"{_CARD} .molviewer-cell-readout").inner_text()

    # The button says what it needs while it cannot run.
    assert page.locator("#pv-cell-from-selection").is_disabled()
    assert "two atoms" in page.locator("#pv-cell-from-selection").get_attribute("title")

    _pick_atom(page, 1)                       # O at the origin
    _pick_atom(page, 2)                       # H at (0.957, 0, 0)
    page.wait_for_function(
        "() => !document.getElementById('pv-cell-from-selection').disabled",
        timeout=WAIT_MS)
    page.locator("#pv-cell-from-selection").click()

    row_a = [float(v) for v in _cell_boxes(page)[:3]]
    assert abs(row_a[0] - 0.957) < 1e-3, row_a
    assert abs(row_a[1]) < 1e-3 and abs(row_a[2]) < 1e-3, row_a
    # The chooser carries each axis's length, so all three read from one control.
    assert "0.957" in page.locator("#pv-cell-axis").inner_text()
    # NOTHING WAS COMMITTED: MolView's read-only Cell page still says what it did.
    assert page.locator(f"{_CARD} .molviewer-cell-readout").inner_text() \
        == mirror_before, "the gesture committed; it must only stage"


def test_the_click_order_is_the_axis_direction(page, app_at, labelled_xyz):
    """§ 7: the axis runs from the atom clicked FIRST to the one clicked SECOND,
    so the same pair the other way round negates it.

    That is not a nicety — it is the stated way out of a mirrored cell
    (`cell.left_handed`'s note), so it has to be true rather than
    approximately true.

    The gesture reads the RULER, whose list is ordered by construction and is
    a different track from the selection (`molview.md` §§ 9.5, 11.6).

    Opening the Cell tab turns the ruler on, which is why the picks below land
    in it: `pickAtom` routes by whether measuring is on, so the same click that
    would select an atom measures one instead.
    """
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.locator("#optab-btn-cell").click()
    _cell_explicit(page)

    _pick_atom(page, 1)
    _pick_atom(page, 2)
    page.wait_for_function(
        "() => !document.getElementById('pv-cell-from-selection').disabled",
        timeout=WAIT_MS)
    page.locator("#pv-cell-from-selection").click()
    forward = [float(v) for v in _cell_boxes(page)[:3]]

    # THE RULER's Clear, not the selection's -- they are separate tracks, and
    # clearing the wrong one leaves the old pair in place so the second never
    # forms.
    _clear_ruler(page)
    _pick_atom(page, 2)
    _pick_atom(page, 1)
    page.wait_for_function(
        "() => !document.getElementById('pv-cell-from-selection').disabled",
        timeout=WAIT_MS)
    page.locator("#pv-cell-from-selection").click()
    back = [float(v) for v in _cell_boxes(page)[:3]]

    assert all(abs(f + b) < 1e-6 for f, b in zip(forward, back)), (
        f"picking the pair the other way round did not negate the axis: "
        f"{forward} vs {back}")


def test_the_cell_tab_reached_by_key_turns_the_ruler_on_and_the_viewer_says_so(
        page, app_at, labelled_xyz):
    """`molview.md` § 11.6 and its § 13.3 row: the Modify card's Cell tab
    turns the ruler on when reached -- by key as by click (`ui-contract.md`
    § 4.1), the same act as the Transform tab's -- and the viewer's readout
    says so, *Measuring is on …* with no atom picked and no Clear, for as long
    as the ruler stays on: another tab opened, the line stays, and a click on
    an atom row picks for the ruler, not the selection; ∡ off, the line is
    gone.  THE SILENT FAILURES: the walk's (2026-12-23) -- the Cell tab left,
    the ruler still on and nothing saying so, an atom row's click going to
    the ruler unseen; and the Cell tab reached by key leaving the ruler off."""
    from playwright.sync_api import expect
    _open(page, app_at)
    _load(page, labelled_xyz)
    readout = page.locator(f"{_CARD} .molviewer-overlay--measure")
    said = page.locator(f"{_CARD} .molviewer-measure-on")
    picks = page.locator(f"{_CARD} .molviewer-measure-line")
    clear = page.locator(f"{_CARD} .molviewer-measure-clear")
    assert not readout.is_visible(), "the ruler was on before the Cell tab"

    # A tab of the strip focused; End opens the Cell tab, the strip's last
    # -- by key alone, the Transform tab never opened.
    page.locator("#optab-btn-atom").focus()
    page.keyboard.press("End")
    expect(page.locator("#optab-btn-cell")).to_have_attribute(
        "aria-selected", "true")
    expect(said, "the Cell tab reached by key: the viewer does not say the "
           "ruler is on").to_be_visible(timeout=WAIT_MS)
    expect(said).to_contain_text("Measuring is on")
    assert picks.count() == 0 and not clear.is_visible()

    page.locator("#optab-btn-atom").click()
    expect(said, "another tab opened: the viewer no longer says the ruler is "
           "on").to_be_visible()
    assert picks.count() == 0 and not clear.is_visible(), (
        "another tab opened, no atom picked: a pick line or Clear is shown")
    selected = page.locator(_COUNT).inner_text()
    _pick_atom(page, 1)
    expect(picks).to_have_count(1, timeout=WAIT_MS)
    expect(said).to_be_visible()
    expect(clear).to_be_visible()
    assert page.locator(_COUNT).inner_text() == selected, (
        "an atom row's click selected, with the ruler on")

    page.locator(f"{_CARD} button[aria-label='Measure']").click()
    expect(readout).to_be_hidden(timeout=WAIT_MS)


@pytest.fixture
def hexagonal_sheet_xyz(isolated_projects_root):
    """A 3 x 3 patch of a hexagonal sheet: a0 = (2.5, 0, 0), b0 at 60° to it
    (2.5 Å), each atom at i a0 + j b0 -- the shape the person's hexagonal
    cell was set on, written by the codec that owns the pair."""
    import numpy as np
    from molbuilder.structure import Structure
    from molbuilder.workingcopy_structure import StructureCodec
    a0 = np.array([2.5, 0.0, 0.0])
    b0 = np.array([1.25, 2.5 * np.sqrt(3) / 2, 0.0])
    struct = Structure(elements=["C"] * 9, positions=np.array(
        [i * a0 + j * b0 for i in range(3) for j in range(3)]))
    xyz = isolated_projects_root.resolve() / "sheet.xyz"
    StructureCodec().write(struct, xyz)
    return xyz


def test_add_lengthens_the_axis_and_the_span_is_said_for_reference(
        page, app_at, hexagonal_sheet_xyz):
    """`science/junction-cell.md` § 6.1 (the user, 2026-12-05: "the span is
    only displayed as a reference number ... the gap is only applied to the
    axis itself"): Add lengthens the chosen axis by the number typed, its
    direction kept, and says the result first; the whole structure's reach
    along the axis is said beside it, in steps of that axis.  A hexagonal b
    from the first row's atom to the last (two steps of b0, 5 Å): the atoms
    reach 5 Å along it, and adding 1 Å makes b 6 Å.
    THE SILENT FAILURE (the person's, 2026-12-05): the reach taken as the
    atoms' shadow on b's direction, which atoms spread along a stretch (7.5 Å
    here), and the gap added to that rather than to b."""
    _open(page, app_at)
    _load(page, hexagonal_sheet_xyz)
    page.locator("#optab-btn-cell").click()
    _cell_explicit(page)
    rows = ["7.5", "0", "0",
            "2.5", str(2.5 * 3 ** 0.5), "0",
            "0", "0", "10"]
    for i, value in enumerate(rows):
        page.locator("#pv-cell-grid input").nth(i).fill(value)
    page.select_option("#pv-cell-axis", "b")

    said = page.locator("#pv-cell-span").inner_text()
    assert "reaches 5 Å along b" in said, said

    page.fill("#pv-cell-add-len", "1")
    note = page.locator("#pv-cell-add-note").inner_text()
    assert "b becomes 5 + 1 = 6 Å" in note, note
    page.locator("#pv-cell-add").click()
    b = [float(v) for v in _cell_boxes(page)[3:6]]
    length = sum(v * v for v in b) ** 0.5
    assert abs(length - 6.0) < 1e-3, f"b is {b}, {length:.4f} Å, not 6"
    assert abs(b[1] / b[0] - 3 ** 0.5) < 1e-4, f"b turned: {b}"
    assert abs(float(page.input_value("#pv-cell-len")) - 6.0) < 1e-3


def test_the_length_box_follows_the_matrix_as_it_is_typed(
        page, app_at, hexagonal_sheet_xyz):
    """`structure-periodicity.md` § 7: the Length box states the chosen
    axis's length as staged -- typed into the nine boxes, taken off two
    picked atoms, or lengthened by Add -- and the axis chooser names every
    axis's.  THE SILENT FAILURE: the box kept an old length after the matrix
    changed, so Set read a number the matrix no longer held."""
    _open(page, app_at)
    _load(page, hexagonal_sheet_xyz)
    page.locator("#optab-btn-cell").click()
    _cell_explicit(page)
    page.select_option("#pv-cell-axis", "b")
    boxes = page.locator("#pv-cell-grid input")
    for i, value in enumerate(["7.5", "0", "0", "2.5", str(2.5 * 3 ** 0.5),
                               "0", "0", "0", "10"]):
        boxes.nth(i).fill(value)
    assert abs(float(page.input_value("#pv-cell-len")) - 5.0) < 1e-3, (
        page.input_value("#pv-cell-len"))
    boxes.nth(3).fill("5")                      # b = (5, 4.33, 0): 6.614 Å
    assert abs(float(page.input_value("#pv-cell-len"))
               - (25 + 18.75) ** 0.5) < 1e-3, page.input_value("#pv-cell-len")
    assert "6.614" in page.locator("#pv-cell-axis").inner_text()


def test_setting_a_length_keeps_the_direction(page, app_at, labelled_xyz):
    """§ 7: *Set length* rescales the row to the stated magnitude — the spacing
    between periodic images, set without touching where the axis points."""
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.locator("#optab-btn-cell").click()
    _cell_explicit(page)

    _pick_atom(page, 1)
    _pick_atom(page, 3)                       # O -> H at (-0.239, 0.927, 0)
    page.locator("#pv-cell-from-selection").click()
    before = [float(v) for v in _cell_boxes(page)[:3]]

    page.fill("#pv-cell-len", "12")
    page.locator("#pv-cell-set-len").click()
    after = [float(v) for v in _cell_boxes(page)[:3]]

    length = sum(v * v for v in after) ** 0.5
    assert abs(length - 12.0) < 1e-3, f"length not set: {after} -> {length}"

    # SAME DIRECTION, to the precision the panel writes.  Every staged number is
    # rounded at the 6th decimal -- the page's one rounding, because the input
    # IS the value that will be sent -- so the scaled components' ratios agree
    # to ~1e-7, not to machine precision.  The honest assertion is therefore the
    # ANGLE between the two vectors, not the equality of their ratios.
    dot = sum(x * y for x, y in zip(before, after))
    mags = (sum(v * v for v in before) ** 0.5) * length
    assert dot / mags > 1 - 1e-6, (
        f"rescaling turned the axis: {before} -> {after}")
    assert all(a * b > 0 for a, b in zip(before, after) if abs(b) > 1e-6), (
        f"rescaling flipped a component: {before} -> {after}")


def test_one_picked_atom_becomes_the_box_origin(page, app_at,
                                                 labelled_xyz):
    """§ 7: *Use picked atom* beside the origin boxes puts the corner the box is
    drawn from on the selected atom.  Staged, like the other one."""
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.locator("#optab-btn-cell").click()
    _cell_explicit(page)

    assert page.locator("#pv-org-from-selection").is_disabled()
    _pick_atom(page, 3)                       # H at (-0.239, 0.927, 0.000)
    page.wait_for_function(
        "() => !document.getElementById('pv-org-from-selection').disabled",
        timeout=WAIT_MS)
    page.locator("#pv-org-from-selection").click()

    got = [float(page.locator(f"#pv-org-{ax}").input_value()) for ax in "abc"]
    assert abs(got[0] + 0.239) < 1e-3 and abs(got[1] - 0.927) < 1e-3 \
        and abs(got[2]) < 1e-3, got


def _apply_and_wait(page):
    """Press Apply and wait for MolView's readout to show the answer."""
    before = page.locator(f"{_CARD} .molviewer-cell-readout").inner_text()
    page.locator("#pv-apply").click()
    page.wait_for_function(
        "(prev) => (document.querySelector("
        "  '.molviewer-cell-readout')?.innerText || '') !== prev",
        arg=before, timeout=WAIT_MS)


def test_an_origin_is_assigned_on_a_typed_cell_and_automatic_returns(
        page, app_at, labelled_xyz):
    """`model/structure-periodicity.md` § 6.0, *A stated offset*: on a typed
    cell a person may assign the box's origin -- three numbers -- and blank is
    Automatic, the atoms centred by the rule.  Both surfaces
    say which: the editor's origin boxes with their "(default)" tag, and
    MolView's Origin row (molview § 9.3, `getUnitCellOrigin`).  Automatic is a
    gesture too, since once something is typed there is otherwise no way back
    to nothing.

    And what an Apply re-sends is what was typed, to the page's one rounding
    at the 6th decimal (§ 7): a six-decimal lattice length and origin come
    back exactly, through a second Apply as well.  At three decimals they came
    back altered, which is how a re-sent corner once put an atom 1.6e-5 Å past
    a face (§ 6.0).
    """
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.locator("#optab-btn-cell").click()
    _cell_explicit(page)
    _apply_and_wait(page)                     # the molecule's box, now typed

    org = [page.locator(f"#pv-org-{ax}") for ax in "abc"]
    assert [b.input_value() for b in org] == ["", "", ""]
    assert "(Automatic)" in page.locator("#pv-org-tag").inner_text()
    assert "(Automatic)" in _cell_row(page, "Origin")

    page.locator("#pv-cell-grid input").nth(0).fill("12.345678")
    for b in org:
        b.fill("-1.234567")
    _apply_and_wait(page)
    assert [float(b.input_value()) for b in org] == [-1.234567] * 3
    assert float(page.locator("#pv-cell-grid input").nth(0).input_value()) == 12.345678
    assert "Automatic" not in page.locator("#pv-org-tag").inner_text()
    row = _cell_row(page, "Origin")
    assert row.startswith("-1.235, -1.235, -1.235") and "(fixed)" in row, row
    # THE BOX'S CHECK beside the origin boxes while an origin is set (§ 7;
    # the user, 2026-12-10: "checking of all atoms to be within the cell
    # boundary should be provided"): this origin leaves every atom inside.
    page.locator("#pv-org-check").wait_for(state="visible", timeout=WAIT_MS)
    assert "All atoms are inside the cell" in page.locator(
        "#pv-org-inside").inner_text()
    assert page.locator("#pv-org-outside-notes").is_hidden()
    # A second Apply re-sends what the boxes now hold, and nothing drifts.
    # The edit it answers is c's length (the vacuum is hidden under a typed
    # cell); a and the origin ride along untouched.
    page.locator("#pv-cell-grid input").nth(8).fill("15.5")
    _apply_and_wait(page)
    assert [float(b.input_value()) for b in org] == [-1.234567] * 3
    assert float(page.locator("#pv-cell-grid input").nth(0).input_value()) == 12.345678

    page.locator("#pv-org-auto").click()
    _apply_and_wait(page)
    assert [b.input_value() for b in org] == ["", "", ""]
    assert "(Automatic)" in page.locator("#pv-org-tag").inner_text()
    assert "(Automatic)" in _cell_row(page, "Origin")
    assert page.locator("#pv-org-check").is_hidden()   # the rule centres them


def _origin_on_picked_atom_3(page, kind="isolated"):
    """The user's gesture (2026-12-09): the molecule's own box typed -- its
    kinds ``kind`` -- and its origin put on a picked atom, hydrogen 3 at
    (-0.239, 0.927, 0.000), which leaves atoms 0 and 1 below it along b."""
    page.locator("#optab-btn-cell").click()
    _cell_explicit(page)
    if kind == "periodic":
        for ax in "abc":
            page.select_option(f"#pv-axis-{ax}", "periodic")
    _apply_and_wait(page)                     # the molecule's box, typed
    _pick_atom(page, 3)
    page.wait_for_function(
        "() => !document.getElementById('pv-org-from-selection').disabled",
        timeout=WAIT_MS)
    page.locator("#pv-org-from-selection").click()
    _apply_and_wait(page)


@pytest.mark.parametrize("kind", ["periodic", "isolated"])
def test_an_origin_on_a_picked_atom_says_what_it_leaves_outside_and_centres(
        page, app_at, labelled_xyz, kind):
    """`model/structure-periodicity.md` § 7 and § 6.0, *A stated offset*
    (the user, 2026-12-09: "i set a manual origin when i selected the corner
    atom ... i did not see the warning and i thought the run would correct
    it"; "the notification also show up in that cell operation panel"): on a
    typed cell, the origin put on a picked atom leaves the atoms below it
    past the face -- along a periodic b an image (the user's case), along an
    isolated one outside the box -- and beside the origin boxes the Cell
    op-tab's check says so, in the box's own finding naming them and saying
    every calculation keeps the origin; *Centre the atoms* sets it back to
    Automatic and applies, the line goes, and no lattice vector changes
    (2026-12-10: the correction "does not change the type of the cell, the
    size of the cell").  THE SILENT FAILURE: the run handed atoms past the
    face while the person believes molbuilder centres them."""
    _open(page, app_at)
    _load(page, labelled_xyz)
    check = page.locator("#pv-org-check")
    _origin_on_picked_atom_3(page, kind)
    check.wait_for(state="visible", timeout=WAIT_MS)
    assert page.locator("#pv-org-inside").is_hidden()
    said = " ".join(page.locator("#pv-org-outside-notes").inner_text().split())
    assert f"b ({kind}): atom indices 0, 1" in said, said
    assert "every calculation keeps it" in said, said

    cell = _cell_boxes(page)
    before = page.locator(f"{_CARD} .molviewer-cell-readout").inner_text()
    page.locator("#pv-org-centre").click()
    page.wait_for_function(
        "(prev) => (document.querySelector("
        "  '.molviewer-cell-readout')?.innerText || '') !== prev",
        arg=before, timeout=WAIT_MS)
    check.wait_for(state="hidden", timeout=WAIT_MS)
    assert [page.locator(f"#pv-org-{ax}").input_value()
            for ax in "abc"] == ["", "", ""]
    assert "(Automatic)" in _cell_row(page, "Origin")
    assert _cell_boxes(page) == cell, "centring changed a lattice vector"


def test_an_edit_that_happens_takes_the_cell_refusal_down(
        page, app_at, labelled_xyz):
    """`model/structure-periodicity.md` § 7, the Cell op-tab; `web/
    notifications.md` § 3 (a warning never outlives what it warned about):
    a Cell refusal -- an origin half typed -- stays only until an Apply
    lands; then the cell is no longer the one it refused.  THE SILENT
    FAILURE: the refusal still in the message bar beside the cell the next
    Apply made."""
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.locator("#optab-btn-cell").click()
    _cell_explicit(page)
    _apply_and_wait(page)
    page.locator("#pv-org-a").fill("-1.0")
    page.locator("#pv-apply").click()
    refusal = page.locator("#app-notifications .app-notification",
                           has_text="Type all three origin numbers")
    refusal.wait_for(state="visible", timeout=WAIT_MS)
    for ax in "bc":
        page.locator(f"#pv-org-{ax}").fill("-1.0")
    _apply_and_wait(page)
    refusal.wait_for(state="detached", timeout=WAIT_MS)


# --------------------------------------------------------------------- #
#  An edit lands, and the page notices (molview § 1.1, § 8.4)           #
# --------------------------------------------------------------------- #

def test_selecting_an_atom_wakes_the_controls_that_need_one(
        page, app_at, labelled_xyz):
    """Picking an atom enables Delete and names the anchor.

    THE REGRESSION THIS EXISTS FOR.  ``selectedIndices()`` read
    ``getState().indices`` — no snapshot has that key, so it was
    ``undefined.slice()``, a TypeError on the first line of every refresh, and
    both subscriber paths swallow what a subscriber throws.  Nothing reached the
    console.  Delete, Add, Orient, the anchor readouts, Save state, Retract and
    the timeline indicator never updated again after the page was built.
    """
    _open(page, app_at)
    _load(page, labelled_xyz)
    assert page.locator("#delete-apply").is_disabled()

    _pick_atom(page, 1)
    page.wait_for_function(
        "() => !document.getElementById('delete-apply').disabled",
        timeout=WAIT_MS)
    assert "#1" in page.locator("#add-anchor-readout").inner_text()


def test_the_edit_survives_a_page_reload(
        page, app_at, labelled_xyz):
    """molview § 11.2a, *Coming back to a session*: "the sequence outlives the
    page" — a fresh viewer ADOPTS the draft already in storage instead of
    re-reading the file, and takes its place on the sequence with it.

    Two things come back here that a reopened page cannot infer: the atoms as
    EDITED — a page that re-read the FILE shows 3, not 2 — and the position on
    the sequence, which a fresh viewer starting at 0 cannot work out.  (The
    delete laid its own point, § 1.1, so on this walk no work sits above #1:
    the draft and point #1 hold the same atoms, and the not-on-the-timeline flag is down.)
    The Init line says what came back, *Restored …*, until the next change.
    """
    _open(page, app_at)
    _load(page, labelled_xyz)
    before = _atom_count(page)

    _pick_atom(page, 1)
    page.wait_for_function(
        "() => !document.getElementById('delete-apply').disabled",
        timeout=WAIT_MS)
    page.locator("#delete-apply").click()
    page.wait_for_function(
        f"() => /of {before - 1} selected/.test("
        "  document.querySelector('.molviewer-selection-count')?.textContent || '')",
        timeout=WAIT_MS)
    # The edit is ON the sequence now, so this is where it put us -- and it is
    # the fact the reopened page below has to bring back.
    page.wait_for_function(
        "() => /saved #1/.test("
        "  document.getElementById('timeline-status').textContent)",
        timeout=WAIT_MS)

    page.reload()
    page.wait_for_selector(_CARD, timeout=WAIT_MS)
    page.wait_for_selector(f"{_CARD} canvas", timeout=WAIT_MS)
    page.wait_for_function(
        "() => /\\d+ of [1-9]\\d* selected/.test("
        "  document.querySelector('.molviewer-selection-count')?.textContent || '')",
        timeout=WAIT_MS)

    assert _atom_count(page) == before - 1, (
        f"the reopened page shows {_atom_count(page)} atoms, not the {before - 1} "
        f"the edit left -- the draft was not adopted, or the FILE was re-read "
        f"and the edit thrown away")
    assert "#1" in page.locator("#timeline-status").inner_text(), (
        "the reopened page does not know where on the sequence it is: the "
        "position is one of the three fields that must travel WITH the draft, "
        "because a fresh viewer starts at 0 and cannot work it out")
    # WHAT CAME BACK, SAID ON THE INIT LINE (tabs.md § 2): *Restored …* in
    # the one wording of a structure that landed, named by its title -- the
    # pair's, as the codec reads it -- until the next change the viewer
    # announces, a Save state among them.
    from playwright.sync_api import expect
    from molbuilder.workingcopy_structure import StructureCodec
    name = StructureCodec().load(labelled_xyz).title
    assert name, "the pair states no title: the line would name its formula"
    expect(page.locator("#status")).to_have_text(
        f"Restored {name} — {before - 1} atoms.", timeout=WAIT_MS)
    page.locator("#save-state").click()
    expect(page.locator("#status")).to_have_text("", timeout=WAIT_MS)


def test_an_empty_canvas_put_back_says_nothing(page, app_at):
    """`tabs.md` § 2: the Init line says only what an action did, and an
    empty canvas put back -- a Clear's, the page reloaded -- is not
    announced: the line stays empty, as it starts, and the header says *no
    structure loaded*.  A molecule built from SMILES, so no file is picked
    in the sidebar to be loaded onto the empty canvas instead.

    THE SILENT FAILURE: 2.116.0 announced the empty canvas it put back as a
    structure that landed, *Restored 0-atom structure (unnamed).*"""
    _open(page, app_at)
    _build_smiles(page, "O")
    page.wait_for_function(
        "() => /of 3 selected/.test(document.querySelector("
        "  '.molviewer-selection-count')?.textContent || '')",
        timeout=WAIT_MS)
    page.locator("#clear-apply").click()
    page.locator("button:has-text('Clear structure')").last.click()
    page.wait_for_function(
        "() => (document.getElementById('edit-status')?.textContent || '')"
        ".includes('Cleared')", timeout=WAIT_MS)

    page.reload()
    page.wait_for_selector(f"{_CARD} canvas", timeout=WAIT_MS)
    # The restore reads the tab's stored state from the server: it has
    # landed once the page's requests are done.
    page.wait_for_load_state("networkidle")
    assert page.locator("#status").inner_text() == "", (
        "the Init line announces the empty canvas the reload put back: "
        f"{page.locator('#status').inner_text()!r}")
    assert page.locator("#title-readout").inner_text() == "no structure loaded", (
        "the header does not say the canvas put back holds nothing: "
        f"{page.locator('#title-readout').inner_text()!r}")


def test_the_export_line_leaves_the_conditions_to_the_viewer(
        page, app_at, labelled_xyz, isolated_projects_root):
    """`molview.md` § 6.8, *An action's line leaves the conditions to the
    viewer*: in the Molbuilder tab's editable viewer, Export → Data → Save
    to project says *saved* and the file's path, and none of the box's
    conditions, which the viewer draws -- the water states no box, so the
    save's answer carries one (`cell.*`).

    THE SILENT FAILURE: 2.116.0's line repeating the box's conditions after
    the path -- a line that went on saying them after the edit that ended
    them."""
    from molbuilder.projects import populate_project_skeleton
    from support.results_export import save_to_project
    populate_project_skeleton(isolated_projects_root / "P", project_name="P")
    _open(page, app_at)
    _load(page, labelled_xyz)
    with page.expect_response("**/api/structure/save") as answered:
        save_to_project(page, "water-export", frames=1,
                        tree=isolated_projects_root, folder="P/user")
    answer = answered.value.json()
    assert [n for n in answer.get("notices") or []
            if n["where"].startswith("cell.")], (
        f"the save's answer carried none of the box's conditions: {answer}")
    # Its text, as `save_to_project` waits for it: the line sits in the
    # Export menu, which may close before it is read.
    said = page.locator(f"{_CARD} .molviewer-export-status").text_content()
    saved = isolated_projects_root / "P" / "user" / "water-export.xyz"
    assert said == f"saved {saved}.", (
        f"the Export line says more than what the save did: {said!r}")


def test_an_edit_changes_the_structure_and_records_itself(
        page, app_at, labelled_xyz):
    """Delete removes the atom, the count follows, and the edit puts ITSELF on
    the timeline.

    The point is laid down INSIDE the viewer's gate when the change lands
    (molview § 1.1, § 11.2: *every edit lays down a point of its own*) — not
    by the page afterwards — so the sequence advancing proves the
    edit reached the model rather than only the screen.

    The badge answers the same for a recorded edit and a refused one, so the
    position is what tells them apart.
    """
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.wait_for_function(
        "() => /saved #0/.test("
        "  document.getElementById('timeline-status').textContent)",
        timeout=WAIT_MS)

    _pick_atom(page, 1)
    page.wait_for_function(
        "() => !document.getElementById('delete-apply').disabled",
        timeout=WAIT_MS)
    page.locator("#delete-apply").click()

    page.wait_for_function(
        "() => /of 2 selected/.test("
        "  document.querySelector('.molviewer-selection-count')?.textContent || '')",
        timeout=WAIT_MS)
    page.wait_for_function(
        "() => /saved #1/.test("
        "  document.getElementById('timeline-status').textContent)",
        timeout=WAIT_MS)
    # THE OP LINE SAYS WHAT THE OP DID (tabs.md § 2): the atoms it removed,
    # from the structure the door handed back against what it held -- the
    # measured defect U1-4 (closed 2.67.1,
    # `docs/archive/2026-10-31-finish-line-review.md`) was one atom deleted
    # and the line saying "Deleted: 18 atoms.", the count it held after.
    assert page.locator("#edit-status").inner_text() == "Deleted 1 atom.", \
        page.locator("#edit-status").inner_text()


# --------------------------------------------------------------------- #
#  The edits that place atoms (molview § 11.1)                          #
#                                                                       #
#  THE SILENT FAILURE: a control renamed in the page, and `viewer.js`    #
#  throwing on it the first time a person uses it.  Each is pressed      #
#  here, and what the door answered read back.                           #
# --------------------------------------------------------------------- #

def _slide(page, slider: str, value) -> None:
    """A range control set to ``value`` as the browser sets one a person
    moves (Playwright's ``fill`` on a range: the value, then the `input` and
    `change` a drag ends with)."""
    page.locator(f"#{slider}").fill(str(value))


def _ready(page, button: str) -> None:
    page.wait_for_function(
        "(id) => !document.getElementById(id).disabled",
        arg=button, timeout=WAIT_MS)


def _applied(page, op: str, button: str) -> dict:
    """``button`` pressed: the structure its door answered the page."""
    with page.expect_response(
            lambda r: r.url.endswith(f"/api/modify/{op}"),
            timeout=WAIT_MS) as answered:
        page.locator(f"#{button}").click()
    answer = answered.value.json()
    assert answer["ok"] is True, answer
    return answer["structure"]


def _said(page, words: str) -> None:
    """The op line says ``words``."""
    page.wait_for_function(
        "(w) => document.getElementById('edit-status').textContent"
        "  .includes(w)", arg=words, timeout=WAIT_MS)


def _at_point(page, point: int) -> None:
    """The timeline line says the tab stands on saved point ``point``
    (molview § 11.2a: the tab shows where Save state and Retract stand)."""
    page.wait_for_function(
        "(n) => new RegExp('saved #' + n + '(?!\\d)')"
        "  .test(document.getElementById('timeline-status').textContent)",
        arg=point, timeout=WAIT_MS)


def test_add_atom_lands_where_its_sliders_say_from_the_picked_atom(
        page, app_at, labelled_xyz):
    """The new atom is the element typed, at the offset the sliders show from
    the one atom selected (molview § 11.1), and the readouts say so before
    anything is sent."""
    _open(page, app_at)
    _load(page, labelled_xyz)
    _pick_atom(page, 2)                       # H at (0.957, 0, 0)
    page.wait_for_function(
        "() => document.getElementById('add-anchor-readout').textContent"
        "  .includes('#2 H')", timeout=WAIT_MS)

    page.locator("#add-element").fill("F")
    _slide(page, "add-dx", 0.5)
    _slide(page, "add-dy", 0)
    _slide(page, "add-dz", 1.5)
    assert page.locator("#add-dx-val").inner_text() == "0.50"
    assert page.locator("#add-dy-val").inner_text() == "0.00"
    assert page.locator("#add-dz-val").inner_text() == "1.50"
    assert page.locator("#add-distance").inner_text().startswith("1.58")

    _ready(page, "add-apply")
    made = _applied(page, "add_atom", "add-apply")
    assert made["elements"] == ["O", "H", "H", "F"]
    assert made["positions"][3] == pytest.approx([1.457, 0.0, 1.5], abs=1e-3)
    _said(page, "Added F: 1 atom.")
    assert _atom_count(page) == 4


def test_orient_lays_the_two_picked_atoms_at_the_tilt_its_controls_say(
        page, app_at, labelled_xyz):
    """First → second at the tilt shown from the axis chosen, the first at the
    origin when Center says so (`modify.orient_along_axis`; molview § 11.1:
    the anchors are the ruler's, in click order).  O→H is 0.957 Å, tilted 30°
    from y in the yz-plane."""
    import math
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.locator("#optab-btn-transform").click()
    _pick_atom(page, 1)                       # O at the origin
    _pick_atom(page, 2)                       # H at (0.957, 0, 0)
    _ready(page, "orient-apply")
    anchors = page.locator("#orient-anchor-readout").inner_text()
    assert "#1 O" in anchors and "#2 H" in anchors, anchors

    page.locator("input[name='orient-axis'][value='y']").check()
    _slide(page, "orient-angle", 30)
    assert page.locator("#orient-angle-val").inner_text() == "30°"
    page.locator("#orient-center").select_option("first")

    made = _applied(page, "orient", "orient-apply")
    tilt = math.radians(30)
    assert made["positions"][0] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    assert made["positions"][1] == pytest.approx(
        [0.0, 0.957 * math.cos(tilt), 0.957 * math.sin(tilt)], abs=1e-3)
    _said(page, "Oriented (y, tilt 30°)")


def test_rotate_turns_the_structure_by_the_angle_its_slider_says(
        page, app_at, labelled_xyz):
    """About the axis chosen, around the centroid by default (molview § 11.1):
    +90° about z takes (x, y) to (-y, x), measured from the centroid."""
    import numpy as np
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.locator("#optab-btn-transform").click()
    _ready(page, "rotate-apply")

    page.locator("input[name='rotate-axis'][value='z']").check()
    _slide(page, "rotate-angle", 90)
    assert page.locator("#rotate-angle-val").inner_text() == "90°"

    made = _applied(page, "rotate", "rotate-apply")
    from molbuilder.workingcopy_structure import StructureCodec
    drawn = StructureCodec().load(labelled_xyz).positions
    centroid = drawn.mean(axis=0)
    away = drawn - centroid
    want = centroid + np.c_[-away[:, 1], away[:, 0], away[:, 2]]
    assert np.allclose(made["positions"], want, atol=1e-3), made["positions"]
    _said(page, "Rotated 90° around z")


# --------------------------------------------------------------------- #
#  The state timeline (molview § 1.1, § 11.2, § 11.2a)                  #
# --------------------------------------------------------------------- #

def test_retract_puts_the_atom_back_with_no_save_state_pressed(
        page, app_at, labelled_xyz):
    """Retract steps back exactly one EDIT, and nobody had to press anything to
    make that true.

    *"all operation should automatically call state save timeline api, such
    that the user always can retract back"* (user, 2026-09-07; molview § 1.1).
    The delete lays down its own point, so one Retract -- § 11.2's `load(-1)`
    -- restores the atom.
    """
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.wait_for_function(
        "() => !document.getElementById('save-state').disabled",
        timeout=WAIT_MS)
    assert page.locator("#undo-op").is_disabled(), \
        "nothing has happened yet, so there is nothing to retract"

    _pick_atom(page, 1)
    page.wait_for_function(
        "() => !document.getElementById('delete-apply').disabled",
        timeout=WAIT_MS)
    page.locator("#delete-apply").click()
    page.wait_for_function(
        "() => /of 2 selected/.test("
        "  document.querySelector('.molviewer-selection-count')?.textContent || '')",
        timeout=WAIT_MS)
    # THE EDIT ITSELF PUT THIS HERE.  No Save state was pressed.
    page.wait_for_function(
        "() => /saved #1/.test("
        "  document.getElementById('timeline-status').textContent)",
        timeout=WAIT_MS)

    page.locator("#undo-op").click()
    page.wait_for_function(
        "() => /of 3 selected/.test("
        "  document.querySelector('.molviewer-selection-count')?.textContent || '')",
        timeout=WAIT_MS)
    assert "#0" in page.locator("#timeline-status").inner_text()


def test_retract_says_so_when_the_point_it_wanted_is_gone(
        page, app_at, labelled_xyz):
    """A retraction that could not happen must not be reported as one.

    A saved sequence is bounded at its last 30 saves (`workspace.md` § 9.1), so
    the oldest points are deleted as new ones arrive.  `load` answers that
    honestly -- it returns null and leaves `position` alone -- but the caller
    used to throw the answer away and print ``Retracted to state #N`` with "ok"
    styling, N being the position it was ALREADY at.  The user was told a
    retraction happened that did not.

    Reached as a person reaches it: an edit lays down #1 and Save state #2 to
    #30 -- 31 points, so the server's window drops #0 when #30 lands
    (`workspace_storage._STATE_WINDOW`) -- then Retract, back to #1, and once
    more, for the #0 that is gone (measured 2026-11-07: the test takes 11 s,
    8 s more than one that retracts once).
    """
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.wait_for_function(
        "() => !document.getElementById('save-state').disabled",
        timeout=WAIT_MS)

    _pick_atom(page, 1)
    page.wait_for_function(
        "() => !document.getElementById('delete-apply').disabled",
        timeout=WAIT_MS)
    page.locator("#delete-apply").click()
    # The EDIT lays down #1 (§ 11.2); Retract wants #0.
    _at_point(page, 1)

    for point in range(2, 30):
        page.locator("#save-state").click()
        _at_point(page, point)
    # The 31st point, #30: its write is the one the window drops #0 on.
    with page.expect_response(
            lambda r: r.url.endswith("/api/workspace-storage/write")
            and (r.request.post_data_json or {}).get("state_index") == 30,
            timeout=WAIT_MS):
        page.locator("#save-state").click()
    _at_point(page, 30)
    for point in range(29, 0, -1):
        page.locator("#undo-op").click()
        _at_point(page, point)

    # Retract is offered -- we are at #1, so the button is enabled and the user
    # has every reason to expect it to work.
    assert not page.locator("#undo-op").is_disabled()
    page.locator("#undo-op").click()

    status = page.locator("#edit-status")
    page.wait_for_function(
        "() => /Nothing changed/.test("
        "  document.getElementById('edit-status').textContent)",
        timeout=WAIT_MS)
    text = status.inner_text()
    assert "Retracted to state" not in text, \
        f"retract claimed a move that did not happen: {text!r}"
    # ...SAYING HOW MANY SAVES A TAB KEEPS, the store's own window
    # (`workspace.md` § 9.1).  A guard: the page's own 30 agreed.
    from molbuilder.web.blueprints.workspace_storage import _STATE_WINDOW
    assert f"A tab keeps its last {_STATE_WINDOW} saves." in text, text
    # The shared status vocabulary (ui-contract.md § 5): `.status.warn`.
    assert {"status", "warn"} <= set((status.get_attribute("class") or "").split()), \
        "a refusal styled as success reads as success"
    # And it really did not move.
    assert "#1" in page.locator("#timeline-status").inner_text()


def test_the_timeline_indicator_says_where_you_are(
        page, app_at, labelled_xyz):
    """The point Retract would restore is on screen.

    molview § 11.2: the position on the sequence, and the point `load(-1)` --
    Retract -- lands on; § 11.2a: Save state and Retract are the host's
    controls, so the tab shows where they stand.  A push-only timeline with no
    indicator is a promise the user cannot check:
    "Save state" only means something if you can see that you have not.
    """
    _open(page, app_at)
    _load(page, labelled_xyz)
    page.wait_for_function(
        "() => /saved #0/.test("
        "  document.getElementById('timeline-status').textContent)",
        timeout=WAIT_MS)

    _pick_atom(page, 1)
    page.wait_for_function(
        "() => !document.getElementById('delete-apply').disabled",
        timeout=WAIT_MS)
    page.locator("#delete-apply").click()
    # THE EDIT IS ON THE SEQUENCE, so the indicator says where that put you and
    # which point Retract goes back to.
    page.wait_for_function(
        "() => /saved #1/.test("
        "  document.getElementById('timeline-status').textContent)",
        timeout=WAIT_MS)
    assert "#0" in page.locator("#timeline-status").inner_text(), \
        "the indicator names the point Retract will return to"


# --------------------------------------------------------------------- #
#  Saving to the project (tabs.md § 6; molview § 11.3)                  #
# --------------------------------------------------------------------- #

def test_saving_to_the_project_writes_the_pair_and_remembers_where(
        page, app_at, labelled_xyz, isolated_projects_root):
    """A save writes BOTH files, and the page records the target.

    The pair is the point: coordinates alone lose the labels, and a browser must
    never author the sidecar schema — the server writes both through
    ``StructureCodec.write`` (§ 11.3).  Where they went is the PAGE's note, not
    the viewer's (§ 6.7), and nothing was setting it: ``markSavedTo`` had no
    caller, so the readout still offered "Save as…" straight after a save.

    And saved again under the same name, it asks before it replaces
    (`tabs.md` § 6, step 4: *"An existing file answers 409 {needsOverwrite:
    true, replaces}; the door confirms through `confirmOverwrite`, naming
    what a yes replaces"*): the question names both files of the pair, and
    Cancel writes nothing.  THE SILENT FAILURE: a save that replaces the
    person's pair without asking -- every layer below the page green.
    """
    from molbuilder.projects import populate_project_skeleton
    # A PROJECT TO SAVE INTO, made as New project makes one: a file is placed
    # in a folder below the projects root, never in the root itself
    # (`projects.md` § 4.1).
    project = isolated_projects_root.resolve() / "P"
    populate_project_skeleton(project, project_name="P")
    where = project / "structure"
    _open(page, app_at)
    _load(page, labelled_xyz)

    def save_as(stem):
        # TWO QUESTIONS, in this order: WHERE, then what to call it
        # (`tabs.md` § 6 -- the door owns the destination).
        page.locator("#save-to-source-btn").click()
        where_and_name_answered(page, project, where, stem)

    save_as("saved_by_test")
    page.wait_for_function(
        "() => /Saved/.test(document.getElementById('save-status').textContent)",
        timeout=WAIT_MS)

    assert (where / "saved_by_test.xyz").exists()
    assert (where / "saved_by_test.molstruct.json").exists(), \
        "the sidecar carries the labels; a lone .xyz silently loses them"
    # The saved pair opens through the one read door, its labels with it.
    from molbuilder.workingcopy_structure import StructureCodec
    assert StructureCodec().load(where / "saved_by_test.xyz").labels() == {
        "SOLVENT": [0, 1, 2]}
    assert "saved_by_test.xyz" in page.locator("#save-readout").inner_text()

    # SAVED AGAIN UNDER THE SAME NAME: the one overwrite question, naming
    # both files of the pair; Cancel leaves them as they were -- their bytes
    # and their time, since a rewrite of the same structure writes the same
    # bytes.
    pair = (where / "saved_by_test.xyz", where / "saved_by_test.molstruct.json")
    kept = [(f.read_bytes(), f.stat().st_mtime_ns) for f in pair]
    save_as("saved_by_test")
    question = page.locator("dialog.molbuilder-warning-modal")
    question.wait_for(state="visible", timeout=WAIT_MS)
    said = question.inner_text()
    assert all(f.name in said for f in pair), said
    question.locator("[data-action='cancel']").click()
    question.wait_for(state="hidden", timeout=WAIT_MS)
    assert [(f.read_bytes(), f.stat().st_mtime_ns) for f in pair] == kept


def test_a_save_reminds_before_it_writes_an_origin_that_is_not_automatic(
        page, app_at, labelled_xyz, isolated_projects_root):
    """`web/tabs.md` § 6, step 1 (the user, 2026-12-10: "it should remind user
    for both (a) cell origin is not set to automatic, and (b) there are atoms
    falling outside the boundary"): with the origin on a picked atom, Save to
    project first reminds -- the origin is not Automatic, and the box's own
    finding naming the atoms outside.  Go back writes nothing and opens the
    Cell tab; Save as it is writes the structure as set, its origin kept;
    centred, the save asks nothing of the box.  THE SILENT FAILURE: a
    structure written with its atoms outside the cell, nobody reminded.
    """
    from molbuilder.projects import populate_project_skeleton
    from molbuilder.workingcopy_structure import StructureCodec
    project = isolated_projects_root.resolve() / "P"
    populate_project_skeleton(project, project_name="P")
    where = project / "structure"
    _open(page, app_at)
    _load(page, labelled_xyz)
    _origin_on_picked_atom_3(page)
    reminder = page.locator("#save-reminder")
    page.locator("#optab-btn-atom").click()       # away from the Cell tab

    page.locator("#save-to-source-btn").click()
    reminder.wait_for(state="visible", timeout=WAIT_MS)
    said = " ".join(reminder.inner_text().split())
    assert "origin is fixed" in said, said
    assert "b (isolated): atom indices 0, 1" in said, said
    page.locator("#save-reminder-back").click()
    reminder.wait_for(state="hidden", timeout=WAIT_MS)
    # GO BACK WRITES NOTHING: no question of where, nothing saving.
    assert page.locator("dialog[open]").count() == 0, "Go back asked where"
    assert "Saving" not in page.locator("#save-status").inner_text()
    assert not list(where.glob("*.xyz")), "Go back wrote the structure"
    assert page.locator("#optab-btn-cell").get_attribute(
        "aria-selected") == "true", "Go back did not open the Cell tab"
    assert page.locator("#pv-org-centre").is_visible()

    page.locator("#save-to-source-btn").click()
    reminder.wait_for(state="visible", timeout=WAIT_MS)
    page.locator("#save-reminder-save").click()
    where_and_name_answered(page, project, where, "as_set")
    page.wait_for_function(
        "() => /Saved/.test(document.getElementById('save-status').textContent)",
        timeout=WAIT_MS)
    assert StructureCodec().load(where / "as_set.xyz").offset_by == "person"

    before = page.locator(f"{_CARD} .molviewer-cell-readout").inner_text()
    page.locator("#pv-org-centre").click()
    page.wait_for_function(
        "(prev) => (document.querySelector("
        "  '.molviewer-cell-readout')?.innerText || '') !== prev",
        arg=before, timeout=WAIT_MS)
    page.locator("#save-to-source-btn").click()
    where_and_name_answered(page, project, where, "centred")
    page.wait_for_function(
        "() => /Saved centred/.test("
        "  document.getElementById('save-status').textContent)",
        timeout=WAIT_MS)
    assert reminder.is_hidden()
    assert StructureCodec().load(where / "centred.xyz").engine_offset is None


def test_a_runs_origin_in_a_box_sized_from_the_vacuum_is_checked_and_centred(
        page, app_at, isolated_projects_root):
    """`model/structure-periodicity.md` § 7 and `web/tabs.md` § 6 (the
    user, 2026-12-10: "should remind the user so the user can get back to
    do the operation"): a PySCF result -- its box sized from the vacuum,
    its origin the engine's 0, as the run writes it -- is reminded at the
    save; Go back opens the Cell tab, where the box's check says every atom
    is inside, with *Centre the atoms*.  With the reminder open again,
    *Centre the atoms* there closes it, and Save then writes the structure
    centred.  THE SILENT FAILURE: Go back to a tab with nothing to act on;
    a reminder left standing once nothing holds, Save swallowed under it."""
    import numpy as np
    from molbuilder.cell import to_engine
    from molbuilder.projects import populate_project_skeleton
    from molbuilder.pyscf.input import sidecar_for
    from molbuilder.structure import Structure
    from molbuilder.workingcopy_structure import StructureCodec
    water = Structure(elements=["O", "H", "H"],
                      positions=np.array([[0.0, 0.0, 0.0], [0.957, 0.0, 0.0],
                                          [-0.239, 0.927, 0.0]]))
    project = isolated_projects_root.resolve() / "P"
    populate_project_skeleton(project, project_name="P")
    where = project / "structure"
    # THE PAIR A PYSCF RUN SAVES, by the run's own two calls: its sidecar
    # made at compose time, and the codec writing it beside the engine's
    # coordinates (`pyscf.input.emit_save_helper`).
    pair = isolated_projects_root.resolve() / "water_optimized.xyz"
    StructureCodec().write_moved(pair, water.elements,
                                 to_engine(water).positions,
                                 sidecar_for(water), comment="optimized")
    _open(page, app_at)
    _load(page, pair)
    reminder = page.locator("#save-reminder")
    check = page.locator("#pv-org-check")

    page.locator("#save-to-source-btn").click()
    reminder.wait_for(state="visible", timeout=WAIT_MS)
    assert "origin is fixed" in " ".join(reminder.inner_text().split())
    page.locator("#save-reminder-back").click()
    reminder.wait_for(state="hidden", timeout=WAIT_MS)
    check.wait_for(state="visible", timeout=WAIT_MS)
    assert page.locator("#pv-org-a").is_hidden(), "a typed cell's origin boxes"
    inside = page.locator("#pv-org-inside")
    assert inside.is_visible(), "no line says every atom is inside"
    assert "All atoms are inside the cell" in inside.inner_text()

    page.locator("#save-to-source-btn").click()
    reminder.wait_for(state="visible", timeout=WAIT_MS)
    page.locator("#pv-org-centre").click()
    check.wait_for(state="hidden", timeout=WAIT_MS)
    reminder.wait_for(state="hidden", timeout=WAIT_MS)
    page.locator("#save-to-source-btn").click()
    where_and_name_answered(page, project, where, "centred")
    page.wait_for_function(
        "() => /Saved centred/.test("
        "  document.getElementById('save-status').textContent)",
        timeout=WAIT_MS)
    assert StructureCodec().load(where / "centred.xyz").engine_offset is None


def test_the_page_remembers_which_file_it_is_showing_across_a_reload(
        page, app_at, labelled_xyz):
    """The page's own note survives, so Load does not offer to discard your work.

    workspace.md § 4: a page may have several savers, kept apart by their tags,
    and it names this one — *"the Modify tab has a viewer holding a molecule AND
    its own panel state"*.  The viewer saves under `modify`; the page saves under
    `modify:panel`.  Two tags, two slots.

    THE BUG THIS CLOSES.  `loadedFrom` used to live in a closure variable, set
    only by the path that READS A FILE.  When a reload was served by the
    viewer's restore instead — now the normal case — it was empty while a
    structure was plainly on the canvas, so the readout fell back to "only
    picked" after a reload that had lost nothing.

    The reload waits for the note naming the file to be saved: a save is sent
    without waiting (`workspace.md` § 3), one after another, so a reload
    before it lands is a reload before the page had kept anything to come
    back to.
    """
    _open(page, app_at)
    with page.expect_response(
            lambda r: (r.url.endswith("/api/workspace-storage/write")
                       and ((r.request.post_data_json or {}).get("data")
                            or {}).get("loadedFrom")),
            timeout=WAIT_MS):
        _load(page, labelled_xyz)
    page.wait_for_function(
        "() => /^Loaded:/.test("
        "  document.getElementById('load-candidate-readout').textContent)",
        timeout=WAIT_MS)

    # Come back to the tab.
    page.goto(f"{app_at}/molbuilder")
    page.wait_for_selector(_CARD, timeout=WAIT_MS)
    page.wait_for_function(
        "() => /\\d+ of [1-9]\\d* selected/.test("
        "  document.querySelector('.molviewer-selection-count')?.textContent || '')",
        timeout=WAIT_MS)

    page.wait_for_function(
        "() => /^Loaded:/.test("
        "  document.getElementById('load-candidate-readout').textContent)",
        timeout=WAIT_MS)


def test_a_generated_structure_claims_no_file(page, app_at, labelled_xyz):
    """A structure built from SMILES has no file behind it, and the page says so.

    The note is written at the ONE gate every generator comes through, which
    already knows whether a file was involved.  Before, `loadedFrom` was whatever
    the last file load had left there, so a generated molecule inherited a
    filename it had nothing to do with — and the loader readout claimed that file
    was on the canvas.
    """
    _open(page, app_at)
    _load(page, labelled_xyz)          # a real file first, so the note is set
    page.wait_for_function(
        "() => /^Loaded:/.test("
        "  document.getElementById('load-candidate-readout').textContent)",
        timeout=WAIT_MS)

    # Now generate.  It ADDS to what is open (user, 2026-09-07) -- 3 + 9 = 12 --
    # and the note goes to null either way: the canvas is no longer that file.
    page.locator(".modify-init-tab", has_text=re.compile("SMILES", re.I)
                 ).click()
    page.fill("#smiles-input", "CCO")
    page.locator("#smiles-generate-btn").click()
    page.wait_for_function(
        "() => /of 12 selected/.test("
        "  document.querySelector('.molviewer-selection-count')?.textContent || '')",
        timeout=WAIT_MS)

    readout = page.locator("#load-candidate-readout").inner_text()
    assert not readout.startswith("Loaded:"), (
        f"a generated structure is claiming to be the file that was loaded "
        f"before it: {readout!r}"
    )


# --------------------------------------------------------------------- #
#  A checkbox row is laid out inline                                    #
#                                                                       #
#  Contract: docs/web/ui-contract.md § 1 (a page sheet arranges, it does #
#  not re-decide form-control layout).                                  #
#                                                                       #
#  THE DEFECT THIS EXISTS FOR.  The op-block's label rule was a blanket  #
#  `label` descendant selector.  It is there for m/n/layers -- label     #
#  ABOVE a number input -- and it also caught the checkbox row, where    #
#  `flex-direction: column` put the box above its own text and           #
#  `align-items: stretch` widened the <input> to the full row (measured  #
#  384.5px), painting a tick centred in empty space.                     #
#                                                                       #
#  The bug is in the cascade, so this test measures the painted result. #
# --------------------------------------------------------------------- #

#: Every checkbox row on the page: the control that opens its panel, the
#: panel, and the box.
_CHECKBOXES = [
    pytest.param("#optab-btn-slab", "#optab-panel-slab", "#slab-orthogonal",
                 id="slab-orthogonal-cell"),
    pytest.param('.modify-init-tab[data-tab="dna"]', "#init-panel-dna",
                 "#dna-minimize", id="dna-minimize"),
    pytest.param('.modify-init-tab[data-tab="dna"]', "#init-panel-dna",
                 "#dna-relax-clashes", id="dna-relieve-clashes"),
    pytest.param('.modify-init-tab[data-tab="rna"]', "#init-panel-rna",
                 "#rna-minimize", id="rna-minimize"),
    pytest.param('.modify-init-tab[data-tab="peptide"]', "#init-panel-peptide",
                 "#peptide-minimize", id="peptide-minimize"),
]


def _open_panel(page, app_at, opener, panel):
    _open(page, app_at)
    page.locator(opener).click()
    page.wait_for_selector(panel, state="visible", timeout=WAIT_MS)


@pytest.mark.parametrize("opener, panel, box_id", _CHECKBOXES)
def test_a_checkbox_sits_beside_its_own_text(page, app_at, opener,
                                             panel, box_id):
    """The box is before the words and on the same line, at box width; in a
    source panel it starts where the labels above it start, so the panel's
    boxes line up (the shared choice row, `lib/form-components.css`).

    Four questions, because the stacked treatment got the first three wrong
    and 2.98.0 the fourth (its boxes after their words, at x = 423 and 475
    where the labels were at 344): is the label BESIDE the box (not under
    it), do the two share a row, is the box still a box (not stretched
    across the panel), and does it line up with the labels?
    """
    _open_panel(page, app_at, opener, panel)
    box_at = page.locator(box_id)
    box = box_at.bounding_box()
    # The row's words, wherever they sit in it.
    txt = box_at.locator("xpath=../*[not(self::input)][1]").bounding_box()
    row = box_at.locator("xpath=..").bounding_box()
    assert box and txt and row, f"{box_id}'s checkbox row did not render"

    assert txt["x"] >= box["x"] + box["width"] - 1, (
        f"the label starts at x={txt['x']:.1f}, not clear of the box's right "
        f"edge at {box['x'] + box['width']:.1f} -- the box is not before "
        f"its own text (above it, or after it)")

    box_mid = box["y"] + box["height"] / 2
    txt_mid = txt["y"] + txt["height"] / 2
    assert abs(box_mid - txt_mid) <= 4, (
        f"box centre y={box_mid:.1f} and text centre y={txt_mid:.1f} are "
        f"{abs(box_mid - txt_mid):.1f}px apart -- they are not on one row")

    assert box["width"] <= row["width"] / 2, (
        f"the checkbox is {box['width']:.1f}px wide inside a "
        f"{row['width']:.1f}px row -- it has been stretched by the row's "
        f"align-items, which paints the tick centred in empty space")

    if panel.startswith("#init-panel-"):
        label = page.locator(f"{panel} .modify-source-row > span").first
        label_x = label.bounding_box()["x"]
        assert abs(box["x"] - label_x) <= 1, (
            f"the box starts at x={box['x']:.1f} and the labels above it at "
            f"x={label_x:.1f} -- the panel's boxes do not line up")


@pytest.mark.parametrize("kind", ["dna", "rna"])
def test_a_nucleic_panels_fields_start_at_one_x(page, app_at, kind):
    """The Sequence field and the Form and Backend menus under it start at
    one x: the label column fits the widest label ("Sequence").  2.98.0's
    menus started about 14 px left of the field."""
    _open_panel(page, app_at, f'.modify-init-tab[data-tab="{kind}"]',
                f"#init-panel-{kind}")
    xs = {name: page.locator(sel).bounding_box()["x"] for name, sel in (
        ("Sequence", f"#{kind}-input"), ("Form", f"#{kind}-form-select"),
        ("Backend", f"#{kind}-backend-select"))}
    assert max(xs.values()) - min(xs.values()) <= 1, xs


def test_the_download_tooltip_names_the_folder_and_copies_no_list(
        page, app_at, isolated_projects_root):
    """`web/projects.md` § 4: what an archive leaves out is the server's
    list, shown with its size before anything downloads -- the Download
    button's tooltip names the folder and points there.  THE FAILURE IT
    CATCHES: the tooltip's own copy of the left-out list, free to drift from
    the server's."""
    folder = isolated_projects_root / "P"
    folder.mkdir(parents=True, exist_ok=True)
    _open(page, app_at)
    walk_to(page, folder)
    page.wait_for_function(
        "() => (document.getElementById('ps-download-zip-btn') || {}).title"
        "      && document.getElementById('ps-download-zip-btn').title"
        "         .includes('as a .zip')", timeout=WAIT_MS)
    title = page.locator("#ps-download-zip-btn").get_attribute("title")
    assert "Download P as a .zip" in title, title
    assert ".git" not in title and ".binsnapshots" not in title, title
    assert "shown first" in title, title


def test_a_files_size_in_the_sidebar_is_the_servers_words(
        page, app_at, isolated_projects_root):
    """`web-api.md`, `/api/files/list`; `units.size_words`: the sidebar
    draws a file's size in the words every line about a file's size uses
    -- *17.4 KB* -- the server's.  THE FAILURE IT CATCHES: the sidebar
    wording bytes its own way (*17 K*) beside the server's spelling."""
    from molbuilder.units import size_words
    folder = isolated_projects_root / "P" / "sizes"
    folder.mkdir(parents=True)
    (folder / "notes.txt").write_bytes(b"x" * 17_800)
    _open(page, app_at)
    walk_to(page, folder)
    row = page.locator("li", has=page.locator(".ps-entry-name",
                                              has_text="notes.txt"))
    meta = row.locator(".ps-entry-meta").first
    meta.wait_for(timeout=WAIT_MS)
    assert meta.inner_text() == size_words(17_800) == "17.4 KB"


# --------------------------------------------------------------------- #
#  The Slab panel's lattice constant                                      #
#                                                                       #
#  Contract: docs/science/junction-cell.md § 2.2 (the references, one   #
#  list); docs/web/tabs.md, the Slab op-tab (the box never blank).      #
# --------------------------------------------------------------------- #

def test_the_slab_panel_offers_the_servers_lattice_references(
        page, app_at):
    """`science/junction-cell.md` § 2.2; `modify.LATTICE_REFERENCES`: the
    Slab panel offers the server's lattice references, each by its word,
    then Custom; the first, the default, is checked and its value fills the
    box; another picked fills the box with its own.  THE FAILURE IT
    CATCHES: the meta route's `lattice_references` missing or renamed -- the
    panel offering Custom alone, its box empty.  (A copy of the list on the
    page that agrees with the server passes; that is review's to find.)"""
    from molbuilder.modify import LATTICE_REFERENCES, load_fcc_lattice_full
    gold = load_fcc_lattice_full()["Au"]
    _open(page, app_at)
    page.locator("#optab-btn-slab").click()
    page.wait_for_selector("#optab-panel-slab", state="visible",
                           timeout=WAIT_MS)
    page.wait_for_function(
        "() => document.getElementById('slab-element').value === 'Au'",
        timeout=WAIT_MS)
    offered = page.eval_on_selector_all(
        'input[name="slab-lattice-ref"]',
        "ns => ns.map(n => [n.value, n.checked, "
        "n.closest('label').textContent.trim()])")
    assert [(v, w) for v, _, w in offered] == [
        *((column, word[0].upper() + word[1:])
          for _, column, word in LATTICE_REFERENCES),
        ("custom", "Custom")], offered
    first, second = (column for _, column, _ in LATTICE_REFERENCES[:2])
    assert [v for v, on, _ in offered if on] == [first], offered
    assert page.locator("#slab-a").input_value() == f"{gold[first]:.4f}"
    page.locator(f'input[name="slab-lattice-ref"][value="{second}"]').check()
    page.wait_for_function(
        "(want) => document.getElementById('slab-a').value === want",
        arg=f"{gold[second]:.4f}", timeout=WAIT_MS)


def test_the_cell_and_slab_choices_are_the_servers_words(page, app_at):
    """`model/structure-periodicity.md` (an axis's kinds,
    `structure.AXIS_KINDS`, in its order); `add_slab`'s growth (`+z`, the
    default, or `-z`) and stacking walk (`ABC`, the default, or `ACB`): the
    Cell panel's axis kinds and the Slab panel's choices are the server's.
    THE FAILURE IT CATCHES: a menu in the page that offers a word the
    operation refuses, or leaves out one it takes."""
    from molbuilder.structure import AXIS_KINDS
    SLAB_GROWS, SLAB_SEQUENCES = ("+z", "-z"), ("ABC", "ACB")
    _open(page, app_at)
    page.locator("#optab-btn-cell").click()
    for ax in "abc":
        offered = page.eval_on_selector_all(
            f"#pv-axis-{ax} option", "os => os.map(o => o.value)")
        assert offered == list(AXIS_KINDS), (ax, offered)
        # ...AND WITH NO STRUCTURE, the kind a structure with no cell has
        # (`structure-periodicity.md` § 1: all isolated), not the list's first.
        assert page.locator(f"#pv-axis-{ax}").input_value() == "isolated"
    page.locator("#optab-btn-slab").click()
    page.wait_for_selector("#optab-panel-slab", state="visible",
                           timeout=WAIT_MS)
    page.wait_for_function(
        "() => document.getElementById('slab-element').value === 'Au'",
        timeout=WAIT_MS)
    grows = page.eval_on_selector_all(
        'input[name="slab-grow"]', "ns => ns.map(n => [n.value, n.checked])")
    assert [g for g, _ in grows] == list(SLAB_GROWS), grows
    assert [g for g, on in grows if on] == [SLAB_GROWS[0]], grows
    sequences = page.eval_on_selector_all(
        "#slab-sequence option", "os => os.map(o => o.value)")
    assert sequences == list(SLAB_SEQUENCES), sequences


def test_add_slab_with_the_box_empty_says_so_and_sends_nothing(
        page, app_at):
    """`web/tabs.md`, the Slab op-tab: "Add slab with the box empty sends
    nothing and says what to do".  THE SILENT FAILURE: a blank box read as
    `Number("")`, 0, and sent -- the server's refusal in place of the
    panel's sentence."""
    _open(page, app_at)
    page.locator("#optab-btn-slab").click()
    page.wait_for_selector("#optab-panel-slab", state="visible",
                           timeout=WAIT_MS)
    page.wait_for_function(
        "() => document.getElementById('slab-element').value === 'Au'",
        timeout=WAIT_MS)
    sent = []
    page.on("request", lambda r: sent.append(r.url)
            if "/api/modify/" in r.url and r.method == "POST" else None)
    page.locator("#slab-a").fill("")
    page.locator("#slab-apply").click()
    said = page.locator("#slab-lattice-findings li.issue-item")
    said.first.wait_for(state="visible", timeout=WAIT_MS)
    words = said.first.inner_text()
    # WHAT TO DO, in the chapter's words: type the constant or pick a
    # reference.
    assert "type the constant" in words and "pick a reference" in words, words
    assert not sent, sent


# --------------------------------------------------------------------- #
#  "From a bulk run…" -- the measurement's notes are findings           #
#                                                                       #
#  Contract: docs/science/validation.md § 4.1 R2a (a notice is a        #
#  finding, drawn by the one renderer).                                 #
# --------------------------------------------------------------------- #

@pytest.fixture
def stretched_gold(isolated_projects_root):
    """A perfect fcc gold crystal stretched to a = 4.35 Å -- 7% from the
    experimental constant and 5% from PBE's, which the route says at two
    severities."""
    import numpy as np
    from molbuilder.structure import Structure
    from molbuilder.workingcopy_structure import StructureCodec

    a = 4.35
    base = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) * a
    pos = np.vstack([base + np.array([i, j, k]) * a
                     for i in range(2) for j in range(2) for k in range(2)])
    path = isolated_projects_root.resolve() / "Au-stretched.xyz"
    StructureCodec().write(
        Structure(elements=["Au"] * len(pos), positions=pos,
                  cell=np.diag([2 * a] * 3)), path)
    return path


def test_a_measured_lattices_notes_are_rows_each_at_its_own_severity(
        page, app_at, stretched_gold):
    """Every note the route answers with is a row of its own, at its own
    severity and in the route's order; the status line says only what was
    measured; and a value typed into the box takes the notes away, since
    they describe the file the value came from.

    The picker is asked for while the page does not yet know its projects
    root: the sidebar's one request for it (`GET /api/files/roots`) is held
    at the browser until *From a bulk run…* is clicked, then let go, the
    server's own answer -- and the picker opens once the root lands
    (`web/projects.md` § 5).

    MUTATION THIS MUST FAIL AGAINST: the notes joined into the status line
    in the worst one's tone (`modify/slab-panel.js` before 2026-09-27); the
    picker answering null, as a cancel, when it is asked before the root is
    known (`lib/tree-picker.js`'s `pickPath` returning while
    `getProjectsRoot()` is empty).
    """
    held = []
    page.route("**/api/files/roots", lambda route: held.append(route))
    _open(page, app_at)
    page.locator("#optab-btn-slab").click()
    page.wait_for_selector("#optab-panel-slab", state="visible",
                           timeout=WAIT_MS)
    # The panel's menu is in: the element the measurement names is Au.
    page.wait_for_function(
        "() => document.getElementById('slab-element').value === 'Au'",
        timeout=WAIT_MS)

    page.locator("#slab-pick-run").click()
    # THE ORDER IS HELD, not timed: the click loads the picker's module and
    # then asks it, so the root is let through only once that module has
    # loaded here too -- by then the click, first to ask for the module, has
    # asked the picker.
    page.evaluate("() => import('/static/lib/tree-picker.js')")
    assert len(held) == 1, f"the sidebar asked for its root {len(held)} times"
    held.pop().continue_()
    page.unroute("**/api/files/roots")
    row = page.locator(
        f"dialog li.tp-node[data-path$='/{stretched_gold.name}'] > .tp-row")
    row.wait_for(state="visible", timeout=WAIT_MS)
    row.click()
    with page.expect_response("**/api/modify/lattice-from-run") as answer:
        page.locator("dialog [data-action='confirm']").click()
    said = answer.value.json()
    assert said["ok"] is True, said
    notes = said["notes"]
    assert len({n["severity"] for n in notes}) >= 2, (
        f"the crystal should draw notes at two severities; it drew {notes}")

    findings = page.locator("#slab-lattice-findings")
    findings.wait_for(state="visible", timeout=WAIT_MS)
    rows = findings.locator("li.issue-item").all()
    assert [(r.get_attribute("data-severity"),
             r.locator(".issue-msg").inner_text()) for r in rows] == [
        (n["severity"], n["message"]) for n in notes]

    status = page.locator("#app-notifications .app-notification",
                          has_text=stretched_gold.name)
    assert "app-notification--info" in status.get_attribute("class")
    line = status.locator(".app-notification__msg").inner_text()
    assert f"a = {said['a']:.4f} Å" in line, line
    assert not [n for n in notes if n["message"] in line], line

    page.locator("#slab-a").fill("4.2")
    findings.wait_for(state="hidden", timeout=WAIT_MS)
    assert findings.locator("li.issue-item").count() == 0


def test_taking_a_label_off_an_atom_leaves_the_selection_as_it_was(
        page, app_at, labelled_xyz):
    """`web/molview.md` § 1.1, *Tagging atoms*: labels "show as chips you
    can remove"; § 9.5: a click on a row "toggles that atom".  Taking a
    chip off is not a click on its row: the label leaves that atom alone,
    and the selection stays as it was -- in a real page, where a click
    reaches the row around the chip (the node tests' stand-in DOM passes
    no click upward, so only a browser shows it).

    THE SILENT FAILURE: taking a label off also selecting the atom -- the
    next Assign or Isolate acting on an atom the person never picked."""
    _open(page, app_at)
    _load(page, labelled_xyz)
    chips = page.locator(f"{_CARD} .molviewer-atoms-table "
                         ".molviewer-selection-tag-remove")
    chips.first.wait_for(timeout=WAIT_MS)
    before = (chips.count(), page.locator(_COUNT).inner_text())
    assert before[1].startswith("0 of 3"), before
    chips.first.click()
    page.wait_for_function(
        "(a) => document.querySelectorAll(a.sel).length === a.n - 1",
        arg={"sel": f"{_CARD} .molviewer-atoms-table "
                    ".molviewer-selection-tag-remove", "n": before[0]},
        timeout=WAIT_MS)
    assert page.locator(_COUNT).inner_text() == before[1], (
        before, page.locator(_COUNT).inner_text())



def test_a_picture_saved_under_a_name_taken_leaves_the_first_alone(
        page, app_at, labelled_xyz, isolated_projects_root):
    """`web/projects.md` § 5, the picture's door (`molview-doors.js`
    `saveBinary`): a picture saved to the project under a name a file
    already holds is written under a name nothing holds -- the server's
    `<stem>-2.png` -- and the first is left as it was, its bytes and its
    time: ``autoRename`` "keeps a collision from silently clobbering".
    Export → Image → Save to project, twice, the same name.

    THE SILENT FAILURE: the second picture written over the first, with
    nothing asked and nothing said."""
    from molbuilder.projects import populate_project_skeleton
    from support.road import until
    project = isolated_projects_root.resolve() / "P"
    populate_project_skeleton(project, project_name="P")
    where = project / "structure"
    _open(page, app_at)
    _load(page, labelled_xyz)

    def picture():
        card = page.locator(_CARD)
        card.locator(".molviewer-menu summary", has_text="Export").click()
        image = card.locator(".molviewer-export-section", has_text="Image")
        image.wait_for(timeout=WAIT_MS)
        image.locator(".molviewer-export-btn",
                      has_text="Save to project").click()
        page.locator("dialog.molviewer-export-dialog "
                     "[data-action='confirm']").click()
        where_and_name_answered(page, project, where, "picture")

    picture()
    first = where / "picture.png"
    until(first.is_file, within=30, what="the first picture written")
    kept = (first.read_bytes(), first.stat().st_mtime_ns)
    picture()
    until(lambda: len(list(where.glob("picture*.png"))) == 2, within=30,
          what="the second picture written beside the first")
    assert (first.read_bytes(), first.stat().st_mtime_ns) == kept


@pytest.fixture
def carried_xyz(tmp_path, monkeypatch):
    """A pair saved from a run that carried two records in
    (`model/structure.md` § 2.2a): three calculations on the road, each
    described on the pair the one before's run left, and the structure the
    third's run gives saved -- its own run's record, and in its record
    history the first's and the second's (`support.road.carried_into_runs`).
    Served from that tree: the live server reads the projects root at call
    time.  Answers the pair's path, the second and third runs, and the
    first run's record's source."""
    from support.road import carried_into_runs, road_tree
    tree = road_tree(tmp_path, monkeypatch)
    (_, _, first, _), (_, second, _, _), (_, third, _, saved) = (
        carried_into_runs(tree, runs=3))
    return saved, second, third, first.info["calculation"]["source"]


def test_the_record_history_a_run_left_is_shown_and_cleared_when_asked(
        page, app_at, carried_xyz):
    """`web/molview.md` § 8.4a, `model/structure.md` § 2.2a (the user,
    2026-12-09: "only remove that when user confirms"): on the Molbuilder
    tab, a pair saved from a run that carried two records in is opened, and
    the Metadata page's Record history shows each -- which record, why it
    left and for which run, read only, never an entry of the tree; the
    filter on a record's name shows its record whole; Clear asks first,
    naming its record: No keeps the line, Yes takes that line alone out, and
    the last line's Clear takes the section.  THE SILENT FAILURE: the records
    the structure carried into its runs nowhere on the page, editable as an
    entry, or gone at one click -- all of them."""
    from playwright.sync_api import expect
    from molbuilder.projects import address
    path, second, third, source = carried_xyz
    errors = _open(page, app_at)
    _load(page, path)
    page.locator(f"{_CARD} .molviewer-panel-tab-option",
                 has_text="Metadata").first.click()
    history = page.locator(f"{_CARD} [data-info-history]")
    lines = history.locator("[data-history-at]")
    expect(lines).to_have_count(2)
    first = history.locator('[data-history-at="0"]')
    expect(first.locator(".molviewer-info-key").first).to_have_text("calculation")
    expect(first.locator(".molviewer-info-sum").first).to_contain_text(
        f"left when it entered {address(second.folder)}")
    expect(first.locator(".molviewer-info-sum").first).to_have_attribute(
        "title", re.compile(re.escape(source)))
    # Read only, and never an entry of the tree.
    expect(history.locator("[data-editable]")).to_have_count(0)
    expect(page.locator(
        f'{_CARD} .molviewer-info-entry[data-path="record_history"]')
    ).to_have_count(0)
    # The filter on the record's name shows the record whole.
    page.locator(f"{_CARD} .molviewer-info-filter").fill("calculation")
    expect(first.locator(".molviewer-info-row").first).to_be_visible()
    page.locator(f"{_CARD} .molviewer-info-filter").fill("")
    first.get_by_role("button", name="Clear").click()
    expect(first).to_contain_text("Clear “calculation” from the history?")
    first.get_by_role("button", name="No").click()
    expect(lines).to_have_count(2)
    first.get_by_role("button", name="Clear").click()
    first.get_by_role("button", name="Yes").click()
    expect(lines).to_have_count(1)
    expect(history.locator('[data-history-at="0"] .molviewer-info-sum').first
           ).to_contain_text(f"left when it entered {address(third.folder)}")
    history.locator('[data-history-at="0"]').get_by_role(
        "button", name="Clear").click()
    history.locator('[data-history-at="0"]').get_by_role(
        "button", name="Yes").click()
    expect(history).to_have_count(0)
    assert errors == [], errors
