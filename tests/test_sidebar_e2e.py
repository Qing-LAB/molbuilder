"""The projects sidebar, in the browser.

* THE PLACE EACH TAB KEEPS (`web/projects.md` § 2): its folder and the file
  picked in it, come back to as left, whatever another tab picked meanwhile.
* A ROW'S MENU stays over its row: a scroll that moves the row closes it, one
  of the tab's own pane does not (`web/projects.md` § 4).
* ITS EDGE BY THE KEYS: an arrow moves it, Enter puts it back (the one drag
  edge, `web/runtime.md` § 3; `web/ui-contract.md` § 4.1).
* HIDDEN WIDE, A DRAWER NARROW: the sidebar hidden on a wide page is, once
  the page narrows (a tab set beside Lab, a window narrowed), the drawer its
  toggle opens, the projects in it (`web/projects.md` § 4, *Layout*;
  `web/ui-contract.md` § 3).
* ITS COSTLIEST QUESTION.  Deleting a whole project removes every file under
  it, and nothing brings it back.  `ui-contract.md` § 11: such a question is
  answered by TYPING the project's name (`projects/dialogs.js`
  ``confirmByTyping``), so a stray Enter or a click on Delete cannot answer
  it.  The dialog is the app's own (`lib/dialog.js`), never the browser's
  ``prompt()`` -- which is why this can be driven at all.
"""
from __future__ import annotations

import re

import pytest
from playwright.sync_api import expect

pytestmark = pytest.mark.e2e


from support.sidebar import WAIT_MS, row, walk_to  # noqa: E402


def test_each_tab_comes_back_to_its_own_folder_and_file(
        page, app_per_test, isolated_projects_root):
    """Each tab keeps its own place -- the folder AND the file picked in it
    -- and a tab never visited starts at the most recent place anywhere
    (`web/projects.md` § 2; the user, 2026-08-19: *"switching back and forth
    should not be trouble"*).

    THE SILENT FAILURE (2026-08-20).  A returning tab came back to its own
    folder but not to its own file: the sidebar's list read the file from
    the slot every tab shares, so what the tab had picked was gone, and
    nothing said so.

    Driven through the tab bar's links and the sidebar's own rows: a file
    picked on the Structure-optimization tab, another in another folder on
    the Molbuilder tab, and back.

    MUTATIONS THIS MUST FAIL AGAINST: the file kept on re-listing read from
    the shared slot; every page keyed alike."""
    from playwright.sync_api import expect
    proj = isolated_projects_root.resolve() / "P"
    here, there = proj / "structure", proj / "optimization" / "run"
    here.mkdir(parents=True)
    there.mkdir(parents=True)
    x, y = here / "x.xyz", there / "y.xyz"
    for f in (x, y):
        f.write_text("1\n\nH 0 0 0\n")

    def shows(folder, file):
        """The sidebar on ``folder``, ``file`` picked: its row marked
        (`projects.md` § 4: *"The selected file's row is highlighted"*)."""
        expect(page.locator(".ps-crumb.is-current")).to_have_attribute(
            "title", str(folder), timeout=WAIT_MS)
        expect(row(page, file)).to_have_class(
            re.compile(r"\bis-selected\b"), timeout=WAIT_MS)

    page.goto(f"{app_per_test}/structure-optimization")
    walk_to(page, x)
    shows(here, x)

    # A TAB OF THE PAGE'S GROUP, on the line's ribbon (`tabs.md` § 1).
    page.locator('.app-tabs__ribbon a[href="/molbuilder"]').click()
    shows(here, x)
    walk_to(page, y)
    shows(there, y)

    page.locator('.app-tabs__ribbon a[href="/structure-optimization"]').click()
    shows(here, x)


def test_a_project_is_deleted_only_once_its_name_is_typed(
        page, app_per_test, isolated_projects_root):
    """Esc answers no even with the name typed, Enter on the empty field and
    the disabled Delete answer nothing, and the project stays; its name typed,
    Delete takes it, and the list says so.
    """
    proj = isolated_projects_root.resolve() / "doomed"
    (proj / "structure").mkdir(parents=True)
    (proj / "structure" / "x.xyz").write_text("1\n\nH 0 0 0\n")
    native = []
    page.on("dialog", lambda d: (native.append(d.message), d.dismiss()))

    page.goto(f"{app_per_test}/molbuilder", wait_until="domcontentloaded")
    doomed = row(page, proj)
    doomed.wait_for(state="visible", timeout=WAIT_MS)
    asked = page.locator("dialog.mb-dialog[open]")

    def ask():
        doomed.locator(".ps-entry-kebab").click()
        page.locator(".ps-entry-menu-item", has_text="Delete project").click()
        asked.wait_for(state="visible", timeout=WAIT_MS)

    ask()
    asked.locator("input[data-role='typed']").fill("doomed")
    page.keyboard.press("Escape")
    asked.wait_for(state="detached", timeout=WAIT_MS)
    page.wait_for_timeout(500)
    assert proj.is_dir(), "Esc deleted the project"

    ask()
    typed = asked.locator("input[data-role='typed']")
    delete = asked.locator("[data-action='confirm']")
    typed.press("Enter")
    assert asked.is_visible() and proj.is_dir(), (
        "Enter on the empty field answered the question")
    assert delete.is_disabled(), "Delete could be clicked before the name"
    typed.fill("doome")
    assert delete.is_disabled(), "Delete took a name that is not the project's"

    typed.fill("doomed")
    assert delete.is_enabled()
    delete.click()
    doomed.wait_for(state="detached", timeout=WAIT_MS)
    assert not proj.exists(), "the dialog closed but the project is still there"
    assert native == [], f"a native dialog was opened: {native}"


def test_the_create_bar_makes_a_project_a_folder_and_an_upload(
        page, app_per_test, isolated_projects_root, tmp_path_factory):
    """The sidebar's three actions (`web/projects.md` § 4), each pressed and
    its dialog answered: what it made is on disk and in the list, and the
    sidebar is where the person now works.  A structure picked with its
    sidecar arrives with it: the Upload button takes several files at once
    (`web/projects.md` § 5, `upload`), and never replaces a file there
    (§ 4.1).

    THE SILENT FAILURE: a button losing its id leaves the JS unable to wire
    it: the control renders and does nothing when clicked, with no error
    anywhere."""
    from playwright.sync_api import expect
    from support.road import H2, road_structure
    from molbuilder.workingcopy_structure import StructureCodec
    root = isolated_projects_root.resolve()
    proj = root / "made"
    notes = proj / "user" / "notes"
    # A PAIR WRITTEN ELSEWHERE, as a person brings one in: its held atom and
    # its box in the sidecar.
    on_disk = tmp_path_factory.mktemp("on_disk")
    StructureCodec().write(road_structure(H2), on_disk / "x.xyz")
    picked = [on_disk / "x.molstruct.json", on_disk / "x.xyz"]
    bar = page.locator(".ps-create-bar")
    asked = page.locator("dialog.mb-dialog[open]")

    def on(folder):
        expect(page.locator(".ps-crumb.is-current")).to_have_attribute(
            "title", str(folder), timeout=WAIT_MS)

    def named(button, name):
        bar.locator(button).click()
        asked.wait_for(state="visible", timeout=WAIT_MS)
        # THE NAME RULE IN THE SERVER'S WORDS, as the chapter states them
        # (`web/projects.md` § 5, the helpers' `nameWords`) -- the page's
        # own three phrasings of it gone (2.100.1).
        expect(asked.locator("input[data-role='name']")).to_have_attribute(
            "placeholder", "letters, digits, _ and -")
        asked.locator("input[data-role='name']").fill(name)
        asked.locator("[data-action='confirm']").click()
        asked.wait_for(state="detached", timeout=WAIT_MS)

    page.goto(f"{app_per_test}/molbuilder", wait_until="domcontentloaded")
    expect(bar.locator("#ps-create-project-btn")).to_contain_text(
        "New project", timeout=WAIT_MS)
    on(root)    # drawn after the bar's buttons are wired: `projects-sidebar.js`

    named("#ps-create-project-btn", "made")
    on(proj)
    assert proj.is_dir()
    walk_to(page, proj / "user")

    expect(bar.locator("#ps-create-folder-btn")).to_contain_text(
        "New folder", timeout=WAIT_MS)
    named("#ps-create-folder-btn", "notes")
    on(notes)
    assert notes.is_dir()

    expect(bar.locator("#ps-create-upload-btn")).to_contain_text(
        "Upload", timeout=WAIT_MS)
    bar.locator("#ps-create-upload-btn").click()
    asked.wait_for(state="visible", timeout=WAIT_MS)
    # BOTH FILES PICKED AT ONCE (`web/projects.md` § 5, `upload`): each
    # placed as it came, under its own name (§ 4.1), and SAID WHERE THEY
    # LANDED in one notification.
    asked.locator("input[data-role='files']").set_input_files(
        [str(f) for f in picked])
    asked.locator("[data-action='confirm']").click()
    for f in picked:
        row(page, notes / f.name).wait_for(state="visible", timeout=WAIT_MS)
    assert {f.name: (notes / f.name).read_bytes() for f in picked} == {
        f.name: f.read_bytes() for f in picked}
    said = page.locator("#app-notifications .app-notification",
                        has_text="Uploaded")
    for f in picked:
        expect(said).to_contain_text(f"made/user/notes/{f.name}",
                                     timeout=WAIT_MS)

    # THE SAME NAME AGAIN (`projects.md` § 4.1, the person, 2026-12-24): an
    # upload never replaces a file -- nothing asked, the file there kept,
    # and the notification says to delete it first.
    moved = road_structure(H2)
    moved.positions[:, 2] += 1.0
    again = tmp_path_factory.mktemp("again")
    StructureCodec().write(moved, again / "x.xyz")
    kept = (notes / "x.xyz").read_bytes()
    bar.locator("#ps-create-upload-btn").click()
    asked.wait_for(state="visible", timeout=WAIT_MS)
    asked.locator("input[data-role='files']").set_input_files(
        str(again / "x.xyz"))
    asked.locator("[data-action='confirm']").click()
    expect(page.locator("#app-notifications .app-notification",
                        has_text="delete it first")).to_contain_text(
        "x.xyz", timeout=WAIT_MS)
    expect(page.locator("dialog.mb-dialog[open]")).to_have_count(0)
    assert (notes / "x.xyz").read_bytes() == kept


@pytest.mark.parametrize("scrolled, stays", [
    (".app-content", True), ("#ps-list", False)],
    ids=["the tab's own pane", "the sidebar's list"])
def test_a_rows_menu_closes_only_when_its_row_moves(page, app_per_test,
                                                    calc_dir, scrolled,
                                                    stays):
    """The per-row ``⋯`` menu (`web/projects.md` § 4) stands over its row,
    fixed where the row was: a scroll that moves the row -- the sidebar's
    own list -- closes it, and one that does not -- the pane that holds the
    tab (`ui-contract.md` § 3.1) -- leaves it where it belongs, *Rename…*
    still answering.  THE SILENT FAILURE: the menu shut under the person's
    pointer by a scroll they did not make -- Task setup's pane moves after
    a run-card edit (one probe, 2026-11-12) -- so the click on *Rename…* met
    nothing (`test_task_setup_follows_its_folder_e2e`'s unsaved edit).  The
    viewport is short so that both panes can scroll once the folder is open
    (`process/testing.md` § 5)."""
    from playwright.sync_api import expect
    from support.task_setup_page import task_setup_on
    task_setup_on(page, app_per_test, calc_dir)
    page.set_viewport_size(dict(page.viewport_size, height=600))
    pane = page.locator(scrolled)
    assert pane.evaluate(
        "e => e.scrollTop + e.clientHeight < e.scrollHeight"), (
        f"{scrolled} cannot scroll down, so this row asks nothing")
    # THE ROW'S BUTTON IN VIEW, so opening its menu scrolls nothing.
    kebab = page.locator('button[aria-label="Actions for job-request.json"]')
    shown, there = (page.locator("#ps-list").bounding_box(),
                    kebab.bounding_box())
    top, bottom = shown["y"], shown["y"] + shown["height"]
    assert top <= there["y"] and there["y"] + there["height"] <= bottom, (
        "the row is out of the list's view: opening its menu would scroll")
    kebab.click()
    rename = page.get_by_role("menuitem", name="Rename…")
    expect(rename).to_be_visible(timeout=WAIT_MS)
    # THE SCROLL ARRIVES BEFORE ANYTHING IS ASKED: its event, delivered to
    # the pane, has passed every listener the page holds for it.
    page.evaluate("""(s) => { window.__scrolled = false;
        document.querySelector(s).addEventListener(
            "scroll", () => { window.__scrolled = true; },
            { once: true }); }""", scrolled)
    box = pane.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(0, 200)
    page.wait_for_function("() => window.__scrolled", timeout=WAIT_MS)
    expect(rename).to_have_count(1 if stays else 0)
    if stays:
        rename.click()
        expect(page.locator("dialog.mb-dialog[open]")).to_be_visible(
            timeout=WAIT_MS)


def test_the_sidebar_edge_moves_by_keys(page, app_per_test):
    """An edge a person drags to set a width has a keyboard path, or a person
    on the keys can neither widen the sidebar nor put it back
    (`web/ui-contract.md` § 4.1; `web/runtime.md` § 3, *An edge dragged to
    resize*): the edge takes the keys, an arrow moves it, Enter puts it
    back.  The one drag edge serves the JupyterLab page's boundary the same
    way.

    MUTATIONS THIS MUST FAIL AGAINST: the edge not taking the keys; an arrow
    not moving it; Enter not putting it back."""
    page.goto(f"{app_per_test}/molbuilder")
    page.locator("#projects-sidebar").wait_for(timeout=WAIT_MS)
    width = ("() => document.getElementById('projects-sidebar')"
             ".getBoundingClientRect().width")
    first = page.evaluate(width)
    page.locator("#ps-resize-handle").focus()
    page.keyboard.press("ArrowRight")
    assert page.evaluate(width) > first, (
        "an arrow key did not move the sidebar's edge")
    page.keyboard.press("Enter")
    assert page.evaluate(width) == first, (
        "Enter did not put the sidebar's edge back")


def test_the_drawer_shows_the_projects_after_the_sidebar_was_hidden(
        page, app_per_test):
    """The sidebar hidden on a wide page, then the page narrowed below the
    dock threshold -- a tab set beside Lab, or a narrow window -- is the
    drawer its toggle opens, with the projects in it: a toggle collapses the
    sidebar on desktop, and on a narrow screen it becomes a drawer
    (`web/projects.md` § 4, *Layout*; `web/ui-contract.md` § 3, 786 px).
    Widened again, it is hidden as it was left, the collapse kept for the
    session.  The open drawer's header leaves the drawer's button its room,
    beside the title (`--ps-toggle-room`).

    MUTATIONS THIS MUST FAIL AGAINST: the desktop collapse still hiding the
    sidebar inside the open drawer -- a shaded page with no projects (the
    person, 2026-12-29, after switching between split and full view); the
    button lying over the title ("the button overlaps with "projects"
    title")."""
    page.set_viewport_size({"width": 1280, "height": 800})
    page.goto(f"{app_per_test}/molbuilder")
    sidebar = page.locator("#projects-sidebar")
    sidebar.wait_for(timeout=WAIT_MS)
    page.locator("#ps-collapse-toggle").click()
    expect(sidebar).to_be_hidden(timeout=WAIT_MS)

    page.set_viewport_size({"width": 700, "height": 800})
    page.locator("#ps-mobile-toggle").click()
    expect(sidebar).to_be_visible(timeout=WAIT_MS)
    page.wait_for_function(
        "() => document.getElementById('projects-sidebar')"
        ".getBoundingClientRect().left >= 0", timeout=WAIT_MS)
    expect(sidebar.locator(".ps-title")).to_be_visible()
    button = page.locator("#ps-mobile-toggle").bounding_box()
    title = sidebar.locator(".ps-title").bounding_box()
    assert title["x"] >= button["x"] + button["width"], (
        "the drawer's button lies over the sidebar's title")
    header = sidebar.locator(".ps-header").bounding_box()
    assert button["y"] + button["height"] <= header["y"] + header["height"], (
        "the drawer's button reaches below the sidebar's header")

    page.keyboard.press("Escape")
    page.set_viewport_size({"width": 1280, "height": 800})
    expect(sidebar).to_be_hidden(timeout=WAIT_MS)
    expect(page.locator("#ps-collapsed-handle")).to_be_visible()
