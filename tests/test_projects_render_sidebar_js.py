"""Unit tests for ``renderSidebar(state)`` (sidebar gap M2, #166).

The renderSidebar function is the single point of selection-state-to-
DOM sync.  Wired as a ``projects.onChange`` subscriber so every
``setShared`` / ``navigateTo`` automatically syncs the entry-marker
+ status line -- no inline DOM-mutation calls from click handlers.

These tests verify:
  * setShared fires the subscriber synchronously.
  * Matching entries get ``.is-selected``.
  * Non-matching entries lose ``.is-selected``.
  * Blank file clears all selections + writes "No file selected."
  * Programmatic setShared from another module (the result-list
    dropdown's use case) updates the DOM via the subscriber.

The module runs on a page's DOM (`support.node_esm.run_node`, ``dom``): a
page as the app serves it, the sidebar on it as its template writes it,
after the header's scripts, on Node's own storage -- its rows drawn by
``list.js`` from a folder of the module's tree as the app lists it
(`/api/files/list`, answered by the app on a live server).
"""
from __future__ import annotations

import json

import pytest

from support.node_esm import LIB, run_node, served, served_page

PROJECTS = LIB / "projects"


@pytest.fixture(scope="module")
def folder(isolated_projects_root_module):
    """A folder of the module's tree holding two files, the rows the
    sidebar's list draws."""
    folder = isolated_projects_root_module / "P" / "notes"
    folder.mkdir(parents=True)
    for name in ("file-a.out", "file-b.out"):
        (folder / name).write_text("")
    return folder


#: The sidebar's list started, as the page starts it, and its folder opened
#: (``openDir``, which lists it through the app); what a test reads.
_STARTED = f"""
const list = await import({json.dumps((PROJECTS / "list.js").as_uri())});
const state = await import({json.dumps((PROJECTS / "state.js").as_uri())});
const {{ pageBusy }} = await import({json.dumps((LIB / "page-busy.js").as_uri())});
const A = DIR + "/file-a.out", B = DIR + "/file-b.out";
list.initList();
await list.openDir(DIR);
const selected = (path) => document.querySelector(
    `.ps-entry[data-path="${{path}}"]`).classList.contains("is-selected");
const psSelection = document.querySelector("#ps-actions .ps-selection");
"""


@pytest.fixture
def run_on_the_sidebar(app_at, folder):
    """``snippet`` run on a page as the app at ``app_at`` serves it, after
    the header's scripts, the sidebar's list started on ``folder``
    (:data:`_STARTED`): its answer."""
    page, classic = served_page(app_at, "/task-setup")

    def _run(snippet: str) -> object:
        return run_node(classic,
                        f"const DIR = {json.dumps(str(folder))};\n"
                        + _STARTED + snippet,
                        globals_js=served(app_at), dom=page, storage=True)
    return _run


class TestRenderSidebarSubscriber:

    def test_setShared_marks_matching_entry(self, run_on_the_sidebar):
        out = run_on_the_sidebar('''
            state.setShared(DIR, A);
            console.log(JSON.stringify({
                a_selected: selected(A),
                b_selected: selected(B),
            }));
        ''')
        assert out == {"a_selected": True, "b_selected": False}

    def test_setShared_swaps_selection(self, run_on_the_sidebar):
        """When the user picks a different file, the new one becomes
        selected AND the previous one loses its mark.  Pin both
        sides to catch a regression that "adds without removing"."""
        out = run_on_the_sidebar('''
            state.setShared(DIR, A);
            state.setShared(DIR, B);
            console.log(JSON.stringify({
                a_selected: selected(A),
                b_selected: selected(B),
            }));
        ''')
        assert out == {"a_selected": False, "b_selected": True}

    def test_setShared_blank_file_clears_all(self, run_on_the_sidebar):
        """Empty file ("") clears every entry's selection AND writes
        "No file selected." to the status line."""
        out = run_on_the_sidebar('''
            state.setShared(DIR, A);
            state.setShared(DIR, "");
            console.log(JSON.stringify({
                a_selected: selected(A),
                b_selected: selected(B),
                status:     psSelection.textContent,
            }));
        ''')
        assert out["a_selected"] is False
        assert out["b_selected"] is False
        # Cleared status reads "No file selected."
        assert out["status"] == "No file selected."

    def test_setShared_updates_selection_status_line(self, run_on_the_sidebar,
                                                     folder):
        """The status line names the picked file, in bold, with the full
        path as its tooltip -- what the person reads.

        The line is built from elements, so the name itself is asserted -- as the text a person
        reads, the line's own words and the bold name after them."""
        out = run_on_the_sidebar('''
            state.setShared(DIR, B);
            const strong = psSelection.children[0] || {};
            console.log(JSON.stringify({
                reads:  psSelection.textContent,
                bold:   strong.tagName === "STRONG"
                        && strong.textContent === "file-b.out",
                title:  psSelection.title,
            }));
        ''')
        assert out == {"reads": "Selected: file-b.out", "bold": True,
                       "title": str(folder / "file-b.out")}

    def test_setShared_nonexistent_file_clears_marker(self, run_on_the_sidebar):
        """If the file isn't in the currently-rendered list (e.g.
        renamed mid-flight, or the user navigated to a different
        dir), no entry gets marked AND the previous selection is
        cleared.  Honest UI: don't pretend a non-listed file is
        selected."""
        out = run_on_the_sidebar('''
            state.setShared(DIR, A);
            // A file the folder's list does not hold:
            state.setShared(DIR, DIR + "/never-rendered.out");
            console.log(JSON.stringify({
                a_selected: selected(A),
                b_selected: selected(B),
            }));
        ''')
        # The non-listed file is still recorded in state but no
        # entry visually marks it.  No "magic" selection of a
        # non-rendered row.
        assert out["a_selected"] is False
        assert out["b_selected"] is False

    def test_busy_setShared_does_not_update_dom(self, run_on_the_sidebar):
        """The busy guard (#177, page-wide) rejects
        programmatic setShared while the fence is claimed; subscriber
        must NOT fire so the DOM stays synced to the prior state."""
        out = run_on_the_sidebar('''
            state.setShared(DIR, A);
            pageBusy.claim("Saving FDF...", []);
            const r = state.setShared(DIR, B);
            console.log(JSON.stringify({
                envelope:   r,
                a_selected: selected(A),
                b_selected: selected(B),
            }));
        ''')
        assert out["envelope"]["ok"] is False
        # DOM still shows file-a as selected; the locked setShared
        # was rejected before the subscriber would have run.
        assert out["a_selected"] is True
        assert out["b_selected"] is False

    def test_programmatic_setShared_updates_dom(self, run_on_the_sidebar):
        """The /results tab-level file-picker's use case
        (``lib/results/file-picker.js``): a non-sidebar module calls
        projects.setShared(dir, file) to move the cursor without
        re-listing the directory.  The subscriber syncs the
        sidebar's DOM even though the click came from outside."""
        out = run_on_the_sidebar('''
            state.projects.setShared(DIR, B);
            console.log(JSON.stringify({
                a_selected: selected(A),
                b_selected: selected(B),
            }));
        ''')
        assert out == {"a_selected": False, "b_selected": True}
