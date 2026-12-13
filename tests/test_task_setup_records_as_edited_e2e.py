"""Every card of Task setup says which description it shows, step by step.

`web/task-setup.md` § 2.3: between an edit and its Save the page holds two
descriptions -- the records as edited and the files saved -- and every card
is drawn from one of them; a card drawn from the files says so while they
differ and holds every line composed from them; *Before Prep* lists what
stands between the records and a Prep, each line gone with its cause; a
stage's name is judged as entered, under its cell (§ 5).

THE ROAD WALKED (the user's, 2026-12-07): a SIESTA vibration whose one stage
states its ranks on its own run card, renamed with a hyphen; a stage added
in a group of its own, renamed; Save, refused; the name put right; Save.  On
2.100.2 the page said nothing of the hyphen until Save refused it, the Prep
card kept showing the saved files' one group under the edited table with its
lines as if current, and nothing said the new group's run card states no
ranks.  Driven in the browser on a calculation `molbuilder describe` wrote
(`support.road`), opened as a person opens it (`support.task_setup_page`).
"""
from __future__ import annotations

import json

import pytest

from support.road import CO2, described, road_tree
from support.sidebar import WAIT_MS, walk_to
from support.task_setup_page import (page_free, picked_by_the_page,
                                     task_setup_on, wait_for_file)

#: The name rule's words (`task.Stage`), as the description refuses a name.
_RULE = "must match [A-Za-z0-9_]+"
#: What the Prep card says while the page holds edits (§ 2.3).
_SAVED_FILES = "These are the saved files' groups"
#: A line composed from the saved files, held while they differ (§ 2.3).
_HELD = "(held — composed from the saved files"
#: The one sentence for edits not saved -- the save bar's and *Before
#: Prep*'s (§ 2.3).
_NOT_SAVED = "Edited — not saved: Prep reads the files on disk. Save first."
#: What the Prep card says on a hand-over, which has no saved files (§ 2.3).
_NOTHING_SAVED = "Nothing is saved yet — Save, then Prep."


@pytest.fixture(scope="module")
def flask_server(isolated_projects_root_module):
    from support.live_server import serve
    with serve() as base_url:
        yield base_url


def _vibration(root, card=(("mpi_np", 2), ("omp_threads", 1))):
    """A described SIESTA vibration of CO2 in ``root``: its one stage,
    `freq`, stating ``card`` on its own run card -- its ranks unless told
    otherwise -- as Task setup writes one, the calculation's card stating
    none."""
    with pytest.MonkeyPatch.context() as local:
        return described(road_tree(root.parent, local, CO2),
                         "umbrella/spectrum/CO2", name="CO2",
                         calculation="vibration", execution=None,
                         stages={"freq": {"group": 1,
                                          "execution": dict(card)}})


#: What a person reads, everywhere the page says it.
_SAID = r"""() => {
  const text = (sel) => [...document.querySelectorAll(sel)]
      .filter((n) => !n.closest('[hidden]')).map((n) => n.innerText.trim());
  const one = (id) => { const n = document.getElementById(id);
                        return n && !n.closest('[hidden]') ? n.innerText.trim() : ''; };
  return {
    name_notes: text('#ts-stage-table [id$="-name-note"]'),
    invalid: [...document.querySelectorAll('#ts-stage-table .ts-cell-name')]
        .filter((c) => c.getAttribute('aria-invalid') === 'true')
        .map((c) => c.value),
    todo: one('ts-todo'),
    bar: one('ts-dirty'),
    prep: one('ts-prep'),
    lines: text('#ts-main pre.ts-cmd'),
    held_wraps: [...document.querySelectorAll('#ts-main pre.ts-cmd')]
        .filter((n) => !n.closest('[hidden]')
                       && n.innerText.startsWith('(held'))
        .map((n) => getComputedStyle(n).whiteSpace),
    previews: [...document.querySelectorAll('#ts-main .ts-prep button')]
        .filter((b) => /^Preview/.test(b.textContent)).map((b) => b.disabled),
    saved: one('ts-save-said'),
    plan: one('ts-plan-list') };
}"""


def _said(page) -> dict:
    page_free(page)
    return page.evaluate(_SAID)


def _plan_says(page, words: str) -> None:
    """Wait until *What gets written*'s plan, the edited answer's other
    half, says ``words`` -- the answer for the records as they stand now has
    landed."""
    page.wait_for_function(
        "(w) => (document.getElementById('ts-plan-list') || {innerText: ''})"
        ".innerText.includes(w)", arg=words, timeout=WAIT_MS)


def _renamed(page, row: int, name: str) -> None:
    cell = page.locator(f"#ts-stage-{row}-name")
    cell.fill(name)
    cell.press("Tab")
    page_free(page)


def test_every_card_says_the_records_as_edited_or_the_files_saved(
        page, flask_server, isolated_projects_root):
    """§ 2.3, § 5, § 7a: along the road the module names, each card says
    the records as edited or that it shows the files saved -- the name
    judged as entered, *Before Prep*'s lines each gone with its cause, the
    Prep card holding the saved files' lines, and the edits not saved said
    in one sentence by the save bar and *Before Prep* alike.  THE SILENT
    FAILURES: a card showing the saved files as if current; a refusal
    reached only at Save; one fact said three ways."""
    calc = _vibration(isolated_projects_root)
    on_disk = (calc / "task.json").read_text()
    task_setup_on(page, flask_server, calc)
    picked_by_the_page(page)

    # 1 · THE STAGE RENAMED WITH A HYPHEN: the name judged as entered, under
    # its cell and in *Before Prep*; the Prep card says it shows the saved
    # files and holds its lines; Preview waits on a Save.
    _renamed(page, 0, "freq-coarse")
    _plan_says(page, "cannot be worked out")
    said = _said(page)
    assert any(_RULE in n and "'freq-coarse'" in n
               for n in said["name_notes"]), said
    assert said["invalid"] == ["freq-coarse"], said
    assert _RULE in said["todo"] and _NOT_SAVED in said["todo"], said
    assert said["bar"] == _NOT_SAVED, said
    assert _SAVED_FILES in said["prep"], said
    assert said["lines"] and all(line.startswith(_HELD)
                                 for line in said["lines"]), said
    # ...WRAPPED TO BE READ, its *Save first* never past the block's edge.
    assert said["held_wraps"] and set(said["held_wraps"]) == {"pre-wrap"}, \
        said
    assert said["previews"] and all(said["previews"]), said

    # 2 · A STAGE ADDED, in a group of its own, and renamed: still judged.
    page.click("#ts-add-stage")
    page_free(page)
    _renamed(page, 1, "freq_medium")
    _plan_says(page, "cannot be worked out")
    said = _said(page)
    assert any("'freq-coarse'" in n for n in said["name_notes"]), said
    assert said["invalid"] == ["freq-coarse"], said

    # 3 · SAVE, the hyphen still there: refused, said in the bar, nothing
    # written -- and *Before Prep* said it before the click.
    page.click("#ts-save")
    page.wait_for_function(
        "() => /Not written/.test(document.getElementById('ts-save-said')"
        ".innerText)", timeout=WAIT_MS)
    said = _said(page)
    assert _RULE in said["saved"], said
    assert _RULE in said["todo"], said
    assert (calc / "task.json").read_text() == on_disk

    # 4 · THE NAME PUT RIGHT: its note and its line gone; the second
    # stage's group says why it may not join the first; its run card states
    # no ranks, said in prep's words, under its plan line and in *Before
    # Prep*; the Prep card still says it shows the saved files.
    _renamed(page, 0, "freq_coarse")
    _plan_says(page, "freq_medium")
    said = _said(page)
    assert not said["name_notes"] and not said["invalid"], said
    assert _RULE not in said["todo"], said
    assert "stage 'freq_medium' states no" in said["todo"], said
    assert "stage 'freq_coarse' states no" not in said["todo"], said
    assert "stage 'freq_medium' states no" in said["plan"], said
    assert _NOT_SAVED in said["todo"], said
    assert _SAVED_FILES in said["prep"], said
    assert all(line.startswith(_HELD) for line in said["lines"]), said
    same = page.eval_on_selector("#ts-stage-1-group",
                                 "s => s.options[0].disabled")
    assert same, "the second stage may join the stage it builds on"

    # 5 · SAVE: written; the Prep card is the table's -- two groups, its
    # lines composed, Preview free -- and *Before Prep* keeps only what
    # still stands: the second stage's ranks.
    page.click("#ts-save")
    page.wait_for_function(
        "() => /^Saved/.test(document.getElementById('ts-save-said')"
        ".innerText)", timeout=WAIT_MS)
    page.wait_for_selector("#ts-main:not([aria-busy])", state="attached",
                           timeout=WAIT_MS)
    _plan_says(page, "freq_medium")
    page.wait_for_function(
        "() => !document.querySelector('#ts-main pre.ts-cmd[data-state]')",
        timeout=WAIT_MS)
    # ...AND THE EDITED ANSWER FOR THE FILES AS SAVED, landed: the plan
    # above says the second stage before and after the Save alike.
    page.wait_for_function(
        "(w) => (document.getElementById('ts-todo') || {innerText: ''})"
        ".innerText.includes(w)", arg="stage 'freq_medium' states no",
        timeout=WAIT_MS)
    said = _said(page)
    saved = json.loads((calc / "task.json").read_text())
    assert [s["name"] for s in saved["stages"]] == ["freq_coarse",
                                                    "freq_medium"], saved
    assert _SAVED_FILES not in said["prep"], said
    assert "group 1" in said["prep"] and "group 2" in said["prep"], said
    assert "freq_coarse" in said["prep"] and "freq_medium" in said["prep"], said
    assert said["lines"] and not any(line.startswith(_HELD)
                                     for line in said["lines"]), said
    assert _NOT_SAVED not in said["todo"], said
    assert "stage 'freq_medium' states no" in said["todo"], said


def test_before_prep_is_the_folder_shown(page, flask_server,
                                         isolated_projects_root):
    """`task-setup.md` § 2.1, § 2.3: *Before Prep* is drawn from the state
    of the folder shown -- a calculation whose one stage states no ranks
    says so; the folder above it, which holds no calculation, says nothing
    of it.  On the tree before, the first folder's lines stayed under the
    second's *No description here yet*."""
    from playwright.sync_api import expect
    calc = _vibration(isolated_projects_root, card=())
    task_setup_on(page, flask_server, calc)
    picked_by_the_page(page)
    expect(page.locator("#ts-todo")).to_contain_text(
        "stage 'freq' states no", timeout=WAIT_MS)
    walk_to(page, calc.parent)
    page.wait_for_selector('#ts-state[data-state="empty"]', state="attached",
                           timeout=WAIT_MS)
    page_free(page)
    assert _said(page)["todo"] == "", _said(page)


def test_a_hand_over_is_judged_as_edited(page, flask_server,
                                         isolated_projects_root):
    """`task-setup.md` § 2.3, § 5: a hand-over's records, once its proposal
    is drawn, are judged as a description's -- a stage renamed with a
    hyphen is said under its cell and in *Before Prep* before Save refuses
    it; and the Prep card, the folder holding no saved files, says *Nothing
    is saved yet -- Save, then Prep*.  The hand-over is the Structure
    optimization tab's, written by the hand-over door
    (`support.road.handed_over`)."""
    from playwright.sync_api import expect
    from molbuilder.web.app import create_app
    from support.envelope import envelope
    from support.road import handed_over
    dest = isolated_projects_root / "umbrella" / "optimization" / "handed"
    dest.mkdir(parents=True)
    handed_over(create_app(config={}).test_client(), dest, dict(
        {"structure": envelope(["H", "H"], [[0, 0, 0], [0, 0, 0.74]])},
        engine="pyscf", calculation="optimization", name="handed",
        params={"job_name": "handed"}))
    task_setup_on(page, flask_server, dest)
    wait_for_file(page, "task", "handed")
    page_free(page)
    _renamed(page, 0, "coarse-1")
    expect(page.locator("#ts-stage-0-name-note")).to_contain_text(
        _RULE, timeout=WAIT_MS)
    said = _said(page)
    assert _RULE in said["todo"], said
    assert _NOTHING_SAVED in said["prep"], said
    assert _SAVED_FILES not in said["prep"], said


def test_a_check_that_could_not_be_made_is_never_said_as_a_refusal(
        page, flask_server, isolated_projects_root):
    """`task-setup.md` § 2.3: *Before Prep* says what Save would refuse;
    when the check itself could not be made -- the server's answer lost --
    it says so, *Could not check the records*, never *Save refuses the
    records*.  The answer lost as a dropped connection loses it: the edited
    answer's request answered by an error page."""
    from playwright.sync_api import expect
    calc = _vibration(isolated_projects_root)
    task_setup_on(page, flask_server, calc)
    picked_by_the_page(page)
    page.route("**/api/task-setup/prep-plan",
               lambda route: route.fulfill(status=502, body="Bad Gateway"))
    _renamed(page, 0, "freq_coarse")
    expect(page.locator("#ts-todo")).to_contain_text(
        "Could not check the records", timeout=WAIT_MS)
    assert "Save refuses the records" not in _said(page)["todo"], _said(page)


def test_a_hand_edit_that_does_not_parse_is_said_before_the_click(
        page, flask_server, isolated_projects_root):
    """`task-setup.md` § 2.3: the editor's texts are judged as Save reads
    them -- a comma typed away in the description, by hand, is said in
    *Before Prep* as Save's refusal, in its reader's words, before the
    click.  THE SILENT FAILURE: nothing judged while the text does not
    parse, *Before Prep* and *What gets written* saying the last text that
    did."""
    from playwright.sync_api import expect
    from support.task_setup_page import edited_by_hand, file_text
    calc = _vibration(isolated_projects_root)
    task_setup_on(page, flask_server, calc)
    picked_by_the_page(page)
    text = file_text(page, "task")
    broken = text.replace('",\n', '"\n', 1)
    assert broken != text
    edited_by_hand(page, "task", broken)
    expect(page.locator("#ts-todo")).to_contain_text(
        "Save refuses the records", timeout=WAIT_MS)
    assert "task.json: invalid JSON" in _said(page)["todo"], _said(page)


def test_a_calculation_its_readers_refuse_is_never_said_as_one_save_updates(
        page, flask_server, isolated_projects_root):
    """`task-setup.md` § 8: a calculation whose template its reader refuses
    -- one of another schema, no template of any version (`execution/
    job-contracts.md` § 6.1b) -- opens refused, Save held, and the files
    card says so of its records, never *saving would update it*."""
    import re
    calc = _vibration(isolated_projects_root)
    template = next(calc.glob("*.template.toml"))
    template.write_text(re.sub(r'(?m)^schema\s*=\s*"[^"]*"',
                               'schema = "molbuilder/job-set@2"',
                               template.read_text(), count=1))
    task_setup_on(page, flask_server, calc)
    page.wait_for_selector('#ts-state[data-state="refuse"]',
                           state="attached", timeout=WAIT_MS)
    page_free(page)
    said = [page.eval_on_selector(f"#{i}", "n => n.textContent")
            for i in ("ts-f-task", "ts-f-req")]
    assert all("Save is held" in s for s in said), said
    assert not any("saving would update it" in s for s in said), said


def test_a_group_that_has_run_is_said_beside_the_row_below_through_a_failed_check(
        page, flask_server, isolated_projects_root):
    """`task-setup.md` § 5, *A group that has run is said, never closed*,
    and § 2.3 (a row that has run kept through an answer that refuses the
    records): the row below a group that has run says, beside its group,
    what joining that group means -- and keeps saying it through a check of
    the records that could not be made, as the last answer said.  The
    calculation is prepared here and its first group launched and left
    going (`support.road`; no engine runs).  THE SILENT FAILURE: the row
    below with no word of the group that ran, so a person puts it there and
    learns at prep that it is not prepared."""
    from playwright.sync_api import expect
    from support.road import left_in_the_background, prepared_here
    from support.task_setup_page import edited_by_hand, file_text
    with pytest.MonkeyPatch.context() as local:
        calc, _run, _names = prepared_here(isolated_projects_root.parent,
                                           local, "sleep 60;")
        with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                    calc):
            pass
    task_setup_on(page, flask_server, calc)
    picked_by_the_page(page)
    below = """() => {
        const s = document.getElementById('ts-stage-1-group');
        const note = s && s.closest('td').querySelector('.ts-row-note');
        return note && !note.hidden ? note.innerText : ''; }"""
    # THE SERVER'S WORDS, DRAWN: each backticked name as code
    # (`codeWords`), read without its backticks.
    said = "coarse above has run in group 1's job, without medium"
    page.wait_for_function(f"() => ({below})().includes({json.dumps(said)})",
                           timeout=WAIT_MS)
    before = page.evaluate(below)
    page.route("**/api/task-setup/prep-plan",
               lambda route: route.fulfill(status=502, body="Bad Gateway"))
    edited_by_hand(page, "task", file_text(page, "task") + "\n")
    expect(page.locator("#ts-todo")).to_contain_text(
        "Could not check the records", timeout=WAIT_MS)
    page_free(page)
    assert page.evaluate(below) == before, page.evaluate(below)


def test_a_save_that_changes_a_stage_that_has_run_is_confirmed_and_said(
        page, flask_server, isolated_projects_root):
    """`task-setup.md` § 8: Save writes a change to what a stage that has
    run computes, and *Before Prep* says what it means for it; the save
    bar confirms the write, pointing there, in the warning tone -- and,
    the save confirmed, says nothing more (§ 8: nothing unsaved is said
    only where no save was confirmed).  `coarse` prepared here and launched
    (`support.road`; no engine runs), its mesh cutoff changed by hand in
    the editor and saved.  THE SILENT FAILURE: the bar confirming the write
    and, beside it, *Nothing unsaved* as if no save had been made."""
    from support.road import left_in_the_background, prepared_here
    from support.task_setup_page import edited_by_hand, file_text
    with pytest.MonkeyPatch.context() as local:
        calc, _run, _names = prepared_here(isolated_projects_root.parent,
                                           local, "sleep 60;")
        with left_in_the_background("task", "--stage", "coarse", "--bundle",
                                    calc):
            pass
    task_setup_on(page, flask_server, calc)
    picked_by_the_page(page)
    task = json.loads(file_text(page, "task"))
    # THE COLUMN ADDED and coarse's cell set, as the column picker and the
    # cell write them (§ 5): a stage overrides a column of the table.
    task["varies"] = list(dict.fromkeys([*task.get("varies", []),
                                         "mesh_cutoff"]))
    for st in task["stages"]:
        if st["name"] == "coarse":
            st.setdefault("overrides", {})["mesh_cutoff"] = 555
    edited_by_hand(page, "task", json.dumps(task, indent=2))
    page_free(page)
    page.click("#ts-save")
    page.wait_for_function(
        "() => /^(Saved|Not written)/.test("
        "document.getElementById('ts-save-said').innerText)",
        timeout=WAIT_MS)
    assert page.inner_text("#ts-save-said").startswith("Saved"), \
        page.inner_text("#ts-save-said")
    page.wait_for_selector("#ts-main:not([aria-busy])", state="attached",
                           timeout=WAIT_MS)
    page.wait_for_function(
        "(w) => (document.getElementById('ts-todo') || {innerText: ''})"
        ".innerText.includes(w)",
        arg="coarse has run, and the description now gives it otherwise",
        timeout=WAIT_MS)
    page_free(page)
    bar = page.evaluate("""() => {
        const said = document.getElementById('ts-save-said');
        const why = document.getElementById('ts-save-why');
        return {said: said.innerText, tone: said.getAttribute('data-tone')
                    || said.className,
                why: why && !why.hidden ? why.innerText : ''}; }""")
    assert "Before Prep says what this means for what has run." \
        in bar["said"], bar
    assert "warn" in bar["tone"], bar
    assert bar["why"] == "", bar
    saved = json.loads((calc / "task.json").read_text())
    assert [st.get("overrides", {}).get("mesh_cutoff")
            for st in saved["stages"] if st["name"] == "coarse"] == [555]
