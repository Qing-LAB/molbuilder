"""End-to-end Playwright tests for the projects sidebar's
View/Preview modal — view → edit → save with mtime-based safe
overwrite (task #302, 2026-06-09), through /api/files/write and its
``expected_mtime`` conflict detection.

The editor is a single CodeMirror 5 instance.  The tests open a file as a
person does -- its sidebar row's *View* -- type into the editor, and read what
it shows: its lines' text, its highlighting, its search marks and its cursor,
the buttons and the status line -- and, for what a save did, the file on
disk.  No page hands a test anything of its own.
"""
from __future__ import annotations

import pytest


pytestmark = pytest.mark.e2e


from support.sidebar import WAIT_MS, replace_text, row, walk_to  # noqa: E402


@pytest.fixture
def flask_server(isolated_projects_root):
    """A server for this test, on the test's own projects tree
    (`support.live_server.serve`)."""
    from support.live_server import serve
    with serve() as base_url:
        yield base_url


def _view(page, target_path):
    """``target_path`` opened in the preview modal as a person opens it: its
    row's menu, *View* (`projects.md` § 4), the sidebar walked to its folder
    first -- and the CodeMirror instance mounted."""
    from pathlib import Path
    target = Path(target_path)
    walk_to(page, target)
    row(page, target).locator(".ps-entry-kebab").click()
    page.get_by_role("menuitem", name="View", exact=True).click()
    page.wait_for_function(
        "() => !document.getElementById('ps-preview-modal').hidden",
        timeout=WAIT_MS,
    )
    # The editor drawn -- the vendored bundle loaded, its lines on screen.
    page.wait_for_selector(_LINES, timeout=WAIT_MS)


def _setup(page, base_url, target_path):
    """Open /molbuilder and view ``target_path`` (:func:`_view`)."""
    page.goto(f"{base_url}/molbuilder", wait_until="domcontentloaded")
    _view(page, target_path)


def _close(page):
    """The modal closed by its footer's Close, when it is open."""
    if not page.evaluate(
            "() => document.getElementById('ps-preview-modal').hidden"):
        page.locator(".ps-preview-close-footer").click()
        page.wait_for_function(
            "() => document.getElementById('ps-preview-modal').hidden")


#: THE EDITOR'S LINES ON SCREEN -- CodeMirror draws each as a line element
#: (an empty one holding a zero-width space).
_LINES = "#ps-preview-modal .CodeMirror-code .CodeMirror-line"


def _shows(page, text):
    """Wait until the editor shows ``text`` -- its lines, as drawn."""
    page.wait_for_function(
        "([sel, want]) => Array.from(document.querySelectorAll(sel))"
        "  .map((l) => l.textContent.replace(/\\u200b/g, '')).join('\\n')"
        "  === want", arg=[_LINES, text], timeout=WAIT_MS)


def _highlighting(page):
    """The highlighting the editor shows -- the token classes CodeMirror's
    mode put on the drawn text (``cm-keyword``, ``cm-string`` ...), each the
    colour a person sees -- the search marks aside."""
    return set(page.evaluate(
        "(sel) => Array.from(document.querySelectorAll(sel + ' span'))"
        "  .flatMap((s) => Array.from(s.classList))"
        "  .filter((c) => c.startsWith('cm-') && c !== 'cm-searching'"
        "                 && c !== 'cm-tab')", _LINES))


def _cm_set_value(page, text):
    """Replace the editor's text as a person does
    (`support.sidebar.replace_text`) -- the edit that drives the Save-enable
    + dirty status."""
    replace_text(page, "#ps-preview-modal .CodeMirror", text)


def test_preview_modal_view_edit_save_round_trip(
        page, flask_server, isolated_projects_root):
    """The canonical edit-save round trip (`projects.md` § 4, the preview
    pop-up): open modal → click Edit → modify → click Save → verify file
    on disk + status shows "Saved at ..." → close → reopen → verify new
    content is what's rendered.

    THE SILENT FAILURE: an edit Save never wrote to disk, or a reopened
    file showing the text it had before the save."""
    proj = isolated_projects_root.resolve() / "myproj"
    proj.mkdir()
    target = proj / "notes.txt"
    original = "first line\nsecond line\n"
    target.write_text(original)

    _setup(page, flask_server, str(target))

    # View mode: editor populated with the file content, Edit
    # enabled (file under cap), Save disabled (no edits).
    _shows(page, original)
    assert page.locator("#ps-preview-edit-btn").is_enabled()
    assert page.locator("#ps-preview-save-btn").is_disabled()

    # Click Edit → editor goes editable, button states flip.
    page.locator("#ps-preview-edit-btn").click()
    page.wait_for_function(
        "() => document.getElementById('ps-preview-edit-btn').disabled")
    # Save still disabled — no dirty edits yet.
    assert page.locator("#ps-preview-save-btn").is_disabled()

    # Type the new content; the edit flips Save-enable + status.
    new_content = original + "third line — edited from the modal\n"
    _cm_set_value(page, new_content)
    page.wait_for_function(
        "() => !document.getElementById('ps-preview-save-btn').disabled"
    )
    status = page.locator("#ps-preview-status").inner_text()
    assert "Unsaved" in status, status

    # Save → /api/files/write fires → file on disk updates →
    # status flips to "Saved at HH:MM:SS".
    page.locator("#ps-preview-save-btn").click()
    page.wait_for_function(
        "() => /Saved at/.test("
        "  document.getElementById('ps-preview-status').textContent)",
        timeout=WAIT_MS,
    )
    # File on disk reflects the edit.
    assert target.read_text() == new_content

    # Save button disabled again: nothing dirty.
    assert page.locator("#ps-preview-save-btn").is_disabled()

    # Close + re-open → the saved content is what the editor shows.
    _close(page)
    _view(page, target)
    _shows(page, new_content)


def test_preview_modal_save_handles_mtime_conflict(
        page, flask_server, isolated_projects_root):
    """If the file changes on disk between Read and Save, the
    server returns 409 with a clear message; the modal surfaces
    that in the error slot instead of silently clobbering
    (`projects.md` § 4: *a concurrent change on disk is caught ...
    instead of being silently overwritten*)."""
    proj = isolated_projects_root.resolve() / "myproj"
    proj.mkdir()
    target = proj / "conflict.txt"
    target.write_text("original\n")

    _setup(page, flask_server, str(target))
    _shows(page, "original\n")
    page.locator("#ps-preview-edit-btn").click()
    _cm_set_value(page, "edited in browser\n")
    page.wait_for_function(
        "() => !document.getElementById('ps-preview-save-btn').disabled"
    )

    # An out-of-band write before the user clicks Save: another writer's
    # text, written until the file's mtime is not the one the modal read --
    # the contract is "a different mtime", and a filesystem whose clock
    # ticks coarser than one write is written again, never given a forged
    # stamp.
    import time as _time
    read_at = target.stat().st_mtime_ns
    while True:
        target.write_text("someone else's edit\n")
        if target.stat().st_mtime_ns != read_at:
            break
        _time.sleep(0.01)

    page.locator("#ps-preview-save-btn").click()
    page.wait_for_function(
        "() => /mtime|conflict|changed/i.test("
        "  document.getElementById('ps-preview-error').textContent)",
        timeout=WAIT_MS,
    )
    # Disk content reflects the OTHER writer, not the browser's
    # edit — the safe-overwrite contract held.
    assert target.read_text() == "someone else's edit\n"


def test_preview_modal_disables_edit_for_large_files(
        page, flask_server, isolated_projects_root):
    """`projects.md` § 4: files up to 1 MB are editable, larger ones open
    view-only, and very large ones are paged in as you scroll.  In
    `preview.js`: past `VIEW_ONLY_BYTES` (1 MB) Edit is disabled and the
    editor read-only, with a "use an external editor" hint; past the
    server's largest single read (the stat's `read_max_bytes`, 16 MiB) the
    file is paged in,
    the server's own window (`files._DEFAULT_RANGE_BYTES`, 256 KiB) at a
    time through /api/files/read_range.  Pin
    both halves so a refactor that reads a very large file whole, or
    re-enables Edit on one, surfaces.

    The file is 33 MB of 'A' -- past both caps, so the paged path fires;
    its UTF-8 size is its byte size and its first page lands quickly.  The
    1 MB edit cap alone (a file between 1 and 16 MB) is not reached here."""
    proj = isolated_projects_root.resolve() / "myproj"
    proj.mkdir()
    big = proj / "large.txt"
    # 33 MB > the 16 MB one-read ceiling.  Write in a single shot;
    # trivially compressible at the filesystem layer but the modal sees
    # the full size on stat.
    big.write_text("A" * (33 * 1024 * 1024))

    # WHAT THE PAGE ASKS THE SERVER for this file: a paged read, never the
    # whole file in one read.
    asked = []
    page.on("request", lambda r: asked.append(r.url)
            if "/api/files/read" in r.url else None)
    _setup(page, flask_server, str(big))

    # Edit button must be DISABLED — file is past the cap.
    page.wait_for_function(
        "() => document.getElementById('ps-preview-edit-btn').disabled",
        timeout=WAIT_MS,
    )

    # Status line explains why + advertises the keybindings.
    status = page.locator("#ps-preview-status").inner_text()
    # ...IN THE SERVER'S WORDS for both sizes (`units.size_words`,
    # `web-api.md`'s stat row): the file's and the largest single read.
    from molbuilder.units import size_words
    assert (f"Large file ({size_words(33 * 1024 * 1024)} > "
            f"{size_words(16 * 1024 * 1024)})") in status, status
    assert "external editor" in status, status
    assert "Ctrl-F" in status, (
        "status line should advertise the search keybinding so the "
        "feature is discoverable above the cap"
    )

    # The first page drawn -- the paged path fires its first range read
    # after setting the Edit-disabled state.
    page.wait_for_function(
        "(sel) => (document.querySelector(sel) || {}).textContent"
        "  ?.startsWith('AAAA')", arg=_LINES, timeout=WAIT_MS)
    # Paged in: range reads, and the whole file never read in one.
    assert [u for u in asked if "/api/files/read_range" in u], asked
    assert not [u for u in asked if "/api/files/read?" in u], (
        f"a file past the one-read ceiling was read whole: {asked}")

    # Read-only: typing into it changes nothing it shows.
    first = page.locator(_LINES).first.inner_text()
    page.locator("#ps-preview-modal .CodeMirror").click()
    page.keyboard.type("Z")
    assert page.locator(_LINES).first.inner_text() == first, (
        "a file above the edit cap took an edit -- there is no save path "
        "for a page replaced at its offset")
    assert page.locator("#ps-preview-save-btn").is_disabled()


def test_a_file_that_is_not_text_says_so_in_the_status(
        page, flask_server, isolated_projects_root):
    """`web-api.md`, the files row: a `read` refused because the file is
    not text carries `binary: true`, and the preview says *Binary content*
    from that flag, never from the refusal's words.  A guard: the notice
    read the words before, and said the same."""
    proj = isolated_projects_root.resolve() / "myproj"
    proj.mkdir()
    bad = proj / "binary.dat"
    bad.write_bytes(b"\xff\xfe\xfd\xfc not valid utf-8")
    _setup(page, flask_server, str(bad))
    page.wait_for_function(
        "() => document.getElementById('ps-preview-status').innerText"
        "      .includes('Binary content')", timeout=WAIT_MS)


def test_preview_modal_close_prompts_when_dirty(
        page, flask_server, isolated_projects_root):
    """Closing the modal with unsaved edits asks first -- the one confirm
    (`ui-contract.md` § 11), never the browser's own: Cancel keeps the
    editor open with the edit, the costly answer closes it unsaved."""
    proj = isolated_projects_root.resolve() / "myproj"
    proj.mkdir()
    target = proj / "to_close.txt"
    target.write_text("hello\n")

    _setup(page, flask_server, str(target))
    _shows(page, "hello\n")
    page.locator("#ps-preview-edit-btn").click()
    _cm_set_value(page, "unsaved edit\n")
    page.wait_for_function(
        "() => !document.getElementById('ps-preview-save-btn').disabled"
    )
    native = []
    page.on("dialog", lambda d: (native.append(d.message), d.dismiss()))
    asked = page.locator("dialog.molbuilder-warning-modal[open]")

    # Esc asks the same question -- the key that closes the preview must
    # not also answer the confirm it opens.
    page.keyboard.press("Escape")
    asked.wait_for(state="visible", timeout=WAIT_MS)
    page.wait_for_timeout(300)
    assert asked.is_visible(), "Esc answered the question it had just asked"
    asked.locator("[data-action='cancel']").click()
    asked.wait_for(state="detached", timeout=WAIT_MS)

    # A close: Cancel; the modal stays open.
    page.locator(".ps-preview-close-footer").click()
    asked.wait_for(state="visible", timeout=WAIT_MS)
    asked.locator("[data-action='cancel']").click()
    asked.wait_for(state="detached", timeout=WAIT_MS)
    assert not page.evaluate(
        "() => document.getElementById('ps-preview-modal').hidden"
    ), "modal closed despite the dirty-confirm declining"

    # Second close: the costly answer; the modal closes.
    page.locator(".ps-preview-close-footer").click()
    asked.wait_for(state="visible", timeout=WAIT_MS)
    asked.locator("[data-action='discard']").click()
    page.wait_for_function(
        "() => document.getElementById('ps-preview-modal').hidden"
    )
    assert native == [], f"a native dialog was opened: {native}"
    # The on-disk file was NOT modified (we declined to save).
    assert target.read_text() == "hello\n"


#: `static/vendor/README.md`, *CodeMirror language modes*: each suffix, a
#: text in its language, and the highlighting its mode draws on it -- the
#: token classes a person sees as colour -- ``set()`` for plain text, on
#: purpose for molbuilder's own formats.  The `.md` row comes first: markdown
#: needs xml loaded with it, and no row before it loads xml -- its HTML tag
#: drawn as a tag is that.  JSON is the javascript mode in its JSON setting:
#: a key drawn as a property, which plain JavaScript's block never draws.
_PLAIN = 'def name(): echo "x" # [y]\n'
_HIGHLIGHTED = [
    ("README.md", "# README\n<b>bold</b>\n", {"cm-header", "cm-tag"}),
    ("notes.markdown", "# notes\n", {"cm-header"}),
    ("data.json", '{"name": 1}\n', {"cm-property"}),
    ("tool.js", '{"name": 1}\nvar x;\n', {"cm-keyword"}),
    ("script.py", "def name():\n    return 1\n", {"cm-keyword", "cm-def"}),
    ("H2.template.toml", '[stage]\nname = "x"\n', {"cm-atom", "cm-property"}),
    ("H2_01_coarse.run.sh", 'echo "name"\n', {"cm-builtin", "cm-string"}),
    ("job.bash", 'echo "name"\n', {"cm-builtin", "cm-string"}),
    ("H2.sbatch", 'echo "name"\n', {"cm-builtin", "cm-string"}),
    ("data.xml", '<name a="b"/>\n', {"cm-tag", "cm-attribute"}),
    ("style.css", "a { color: red; }\n", {"cm-tag", "cm-property"}),
    ("conf.yaml", "name: value\n", {"cm-atom", "cm-meta"}),
    ("conf.yml", "name: value\n", {"cm-atom", "cm-meta"}),
    ("H2.fdf", _PLAIN, set()), ("H2.xyz", _PLAIN, set()),
    ("H2.out", _PLAIN, set()), ("H2.log", _PLAIN, set()),
    ("H2.molwatch.log", _PLAIN, set()), ("H2.STRUCT_OUT", _PLAIN, set()),
]
#: What a file must NOT be drawn with: plain JavaScript's block draws no key
#: as a property, which a `.js` read as JSON would.
_NOT_DRAWN = {"tool.js": {"cm-property"}}


def test_the_editor_searches_jumps_and_highlights_what_it_says(
        page, flask_server, isolated_projects_root):
    """The editor's files are vendored -- served by molbuilder itself, no
    CDN (`static/vendor/README.md`) -- and one the bundle lacks fails in
    silence: its script 404s, its command or mode never registers, and the
    editor shows plain text and ignores Ctrl-F.

    Opened as a person opens it, in the preview modal: Ctrl-F brings up the
    search dialog, styled, and a word is found and marked in the file, and
    Alt-G and a line number put the cursor on that line; every suffix the
    README's table names is drawn in its mode's highlighting, molbuilder's
    own formats in plain text -- a file large enough to be paged in
    included, opened right after one that was highlighted -- and the first
    markdown file opened draws its HTML as a tag, through the xml mode it
    needs; no request for an editor file fails.

    MUTATIONS THIS MUST FAIL AGAINST: a mode file missing from the bundle;
    the search, its cursor, the jump addon or the dialog's stylesheet left
    out of the loader; markdown loaded without xml; JSON highlighted as
    plain JavaScript; a paged file left in the last file's mode."""
    proj = isolated_projects_root.resolve() / "myproj"
    proj.mkdir()
    for name, text, _drawn in _HIGHLIGHTED:
        (proj / name).write_text(text)
    failed = []
    page.on("response", lambda r: failed.append(f"{r.status} {r.url}")
            if "/static/vendor/codemirror/" in r.url and r.status >= 400
            else None)
    page.on("requestfailed", lambda r: failed.append(f"failed {r.url}")
            if "/static/vendor/codemirror/" in r.url else None)
    dialog = "#ps-preview-modal .CodeMirror-dialog"

    first, first_text, _ = _HIGHLIGHTED[0]
    _setup(page, flask_server, str(proj / first))
    _shows(page, first_text)
    page.locator("#ps-preview-modal .CodeMirror").click()
    page.keyboard.press("Control+f")
    page.wait_for_selector(dialog, timeout=WAIT_MS)
    # The dialog sits over the editor, as its stylesheet places it.
    assert page.evaluate(
        "(s) => getComputedStyle(document.querySelector(s)).position",
        dialog) == "absolute", "the search dialog drawn without its styles"
    page.keyboard.type("README")
    page.keyboard.press("Enter")
    # The word found, marked where it stands.
    page.wait_for_function(
        "(sel) => Array.from(document.querySelectorAll(sel + ' .cm-searching'))"
        "  .map((s) => s.textContent).join('') === 'README'",
        arg=_LINES, timeout=WAIT_MS)
    # Enter both searches and closes the dialog.
    page.wait_for_selector(dialog, state="detached", timeout=WAIT_MS)
    page.keyboard.press("Alt+g")
    page.wait_for_selector(dialog, timeout=WAIT_MS)
    page.keyboard.type("2")
    page.keyboard.press("Enter")
    # The cursor drawn on line 2.
    page.wait_for_function(
        "(sel) => { const c = document.querySelector("
        "    '#ps-preview-modal .CodeMirror-cursor');"
        "  const l = document.querySelectorAll(sel)[1];"
        "  return !!(c && l) && Math.abs(c.getBoundingClientRect().top"
        "      - l.getBoundingClientRect().top) < 3; }",
        arg=_LINES, timeout=WAIT_MS)

    drawn = {}
    for name, text, _ in _HIGHLIGHTED:
        _close(page)
        _view(page, proj / name)
        _shows(page, text)
        drawn[name] = _highlighting(page)
    wrong = {n: drawn[n] for n, _, want in _HIGHLIGHTED
             if not want <= drawn[n] or (not want and drawn[n])
             or drawn[n] & _NOT_DRAWN.get(n, set())}
    assert not wrong, wrong

    # A file past the one-read ceiling is paged in -- after a .py, its
    # first line one Python would draw.
    big = proj / "big.out"
    big.write_text("def big(): pass\n"
                   + ("x" * 99 + "\n") * (17 * 1024 * 1024 // 100))
    # The sidebar walked up and back down, so the new file has its row.
    _close(page)
    walk_to(page, proj.parent)
    _view(page, proj / "script.py")
    page.wait_for_function(
        "(sel) => !!document.querySelector(sel + ' .cm-keyword')",
        arg=_LINES, timeout=WAIT_MS)
    _close(page)
    _view(page, big)
    page.wait_for_function(
        "(sel) => (document.querySelector(sel) || {}).textContent"
        "  ?.startsWith('def big')", arg=_LINES, timeout=WAIT_MS)
    assert _highlighting(page) == set(), (
        "a paged-in file kept the last file's highlighting")
    assert not failed, failed
