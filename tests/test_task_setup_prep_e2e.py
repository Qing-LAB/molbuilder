"""The buttons produce a working folder — driven, not described.

`task-setup.md` § 7a is the chain this proves, end to end and in one test,
because **every defect this tab had on 2026-09-02 was a break BETWEEN two
steps** and each step looked fine from the one either side of it:

  * the checkpoint tick shipped `checked`, and a ticked checkpoint with no
    note disables Save — so Save was **dead on arrival on every folder** and
    nothing the page wrote ever reached disk;
  * a clean save said nothing at all (success was reported only when the
    preflight had notes), so a dead button and a working one looked alike;
  * the confirmation sat after a folder reload that could throw, and did;
  * one button changed meaning between clicks, keeping that meaning in a
    closure every repaint destroyed — so "Write it" ran a fresh preview;
  * the A13 block reported `-c` as unset while the header carried the config
    default, which is the lie A13 exists to forbid.

Unit tests saw none of it.  Each piece was correct on its own; the chain was
not.  So this test does what a person does — type, Save, Preview, Prep — and
then reads the `.sbatch` that came out.

WHAT ELSE THIS FILE DRIVES, and why it is here rather than in a file of its
own: the fixtures.  `two_stage_dir` + `task_setup_on` give a real folder with
a real description, open in a real browser against a real server, and every claim
below needs exactly that.  A second copy of them elsewhere would be the
duplication worth more than a tidier filename: the machine choice reaching
the copied command and the resolved-facts block, the notify card offering
this machine's channels, the bench grid dropping a reply that arrives
after the axes have moved on, and the rail beside the page fitting its pane
-- here and on the Transport tab.
"""
from __future__ import annotations

import json
import re

import pytest


from pathlib import Path

from support.road import (H2, described, description_with_overrides,
                          ladder_edited, read_request, road_tree, save_both,
                          stage_file, write_request)
from support.sidebar import committed, results_on, walk_to
from support.task_setup_page import (edited_by_hand, file_text, machine,
                                     page_free, picked_by_the_page,
                                     task_setup_on, unfold, wait_for_file)
from support.machines import SLURM, WORKSTATION


@pytest.fixture(autouse=True)
def this_machine_is_a_cluster():
    """THIS MACHINE'S RECORD, where `jobset probe --write` puts it -- a SLURM
    cluster listing its `public` queue, its shell entering an environment by
    `conda activate` -- written for EVERY test: the suite gives each test a
    config directory of its own (`conftest.config_root_is_never_the_
    developers`), and only a prep writes a calculation's copy of the record
    (`configuration.md` M-3), so every calculation of this module, prepared
    or not, reads its machine here.  A test that asks for another machine
    writes its own over it (`_two_stages`)."""
    from conftest import write_machine_record
    from molbuilder.scheduler import Domain, Topology
    write_machine_record(
        scheduler=SLURM, topology=Topology(sockets=2, cores_per_socket=32),
        domains=[Domain(name="public", partition="public", qos="public",
                        max_time="1-00:00:00")])


#: THE ROAD'S H2 with no atom held: what these cards say of a held atom is not
#: their subject.
_FREE_H2 = {**H2, "regions": {}}


def _described_h2(root, name, *, engine="siesta", **stages):
    """An H2 optimization, ``name``, in the project ``root`` of the projects
    tree -- `molbuilder describe` (`support.road`), its one stage `coarse` --
    and ``stages``, each one's overrides, `coarse`'s and any stage after it,
    through Task setup's Save.  Its folder.  The tree may be a module's, so
    describing moves nothing for the test."""
    with pytest.MonkeyPatch.context() as local:
        d = described(road_tree(root.parents[1], local, _FREE_H2,
                                engine=engine),
                      f"{root.name}/optimization/{name}",
                      name=name, engine=engine, stage_strategy="")
    coarse = stages.pop("coarse", None)
    if stages:
        assert ladder_edited({"added": [{"name": n, "overrides": o}
                                        for n, o in stages.items()]}, d)
    if coarse:
        saved = save_both(d, description_with_overrides(d, {"coarse": coarse}),
                          read_request(d))
        assert saved.status_code == 200, saved.get_json()
    return d


@pytest.fixture(scope="module")
def calc_dir(isolated_projects_root_module):
    """A described calculation, on the cluster this machine's record
    names.  The record is not scenery: a rank count is read from one and
    nowhere else, so a folder without it cannot be prepared at all
    (`running-a-job.md` § 3.1)."""
    yield _a_described_probe(isolated_projects_root_module / "prep_e2e")


@pytest.fixture
def unprepped_dir(isolated_projects_root_module):
    """`calc_dir`'s calculation, a fresh one for a test that preps it from
    the start: the module's own is prepared by the first test, and a prepared
    stage is not prepared again (`job-system.md` § 5.0).  Its rank count is
    stated -- the first test types `calc_dir`'s into the card."""
    yield _a_described_probe(isolated_projects_root_module / "prep_e2e_saved",
                             execution={"omp_threads": 1, "mpi_np": 2})


def _a_described_probe(root, execution=None):
    """The calculation `calc_dir` describes, under ``root``: one stage, and
    a run on the cluster's `public` queue that STATES its queue, wall,
    memory and cores per rank (`architecture.md` § 5.2) -- the job request
    says them, and the card adds the rank count the test types."""
    d = _described_h2(root, "probe", coarse={"mesh_cutoff": 200})
    req = read_request(d)
    req["execution"] = execution or {"omp_threads": 1}
    req["allocation"] = {"domain": "public", "time": "0-04:00:00",
                         "mem": "8G"}
    write_request(d, req)
    return d


def _add_a_run_setting(page, name):
    """*+ Add setting* on the run card on show, ``name`` picked first."""
    card = page.locator(".ts-next-step:not([hidden]) .ts-runcard")
    card.locator("select.ts-pick").select_option(name)
    card.locator("button", has_text="Add setting").click()


def _commands_shown(page):
    """Every stage's command lines, once each block has filled -- the
    server composes them (`/api/task-setup/commands`, `task-setup.md`
    § 6.4), so a block is on the page before its lines are."""
    page.wait_for_selector("pre.ts-cmd", state="attached", timeout=20000)
    page.wait_for_function(
        "() => Array.from(document.querySelectorAll('pre.ts-cmd'))"
        "        .every(e => !e.hasAttribute('data-state'))", timeout=20000)
    return page.eval_on_selector_all(
        "pre.ts-cmd", "els => els.map(e => e.textContent)")


def test_the_buttons_produce_a_folder_that_carries_what_the_card_asked_for(
        page, app_at, calc_dir):
    """Type · Save · Preview · Prep — then read the `.sbatch`."""
    task_setup_on(page, app_at, calc_dir)

    # ── the machine, because prep refuses without one ──────────────────
    picked_by_the_page(page)

    # ── SAVE IS HELD WITH NOTHING UNSAVED (task-setup.md § 8) ──────────
    page.wait_for_selector("#ts-save", state="attached", timeout=20000)
    assert page.evaluate("() => document.getElementById('ts-save').disabled"), \
        "Save is offered on arrival, with nothing unsaved"

    # ── type a rank count into the run card's standing row ─────────────
    # A run needs no benchmark, and this description has none; the launch
    # rows stand on the card all the same, "blank until stated"
    # (`task-setup.md` § 6.2b) -- the rank count is stated nowhere, so its
    # row is there, unstated, before anything is typed.
    sel = '.ts-runcard input[aria-label="value for MPI ranks (np)"]'
    page.wait_for_selector(sel, timeout=20000)
    row = _rows(page).get("mpi_np") or {}
    assert row.get("kind") == "unstated" and row.get("value") == "", (
        "the rank count, stated nowhere, does not stand blank on the run "
        f"card: {row}")
    committed(page, sel, "8")
    wait_for_file(page, "request", '"mpi_np"')
    # ...and offered once the page holds an edit.
    page.wait_for_function(
        "() => !document.getElementById('ts-save').disabled", timeout=20000)

    # ── SAVE SAYS WHAT IT DID -- the state it saved first among it ─────
    page.click("#ts-save")
    page.wait_for_function(
        "() => { const n = document.getElementById('ts-save-said');"
        " return n && !n.hidden && /Saved/.test(n.textContent)"
        "   && /state was (saved first|already saved)/.test(n.textContent); }",
        timeout=20000)

    # ...and it reached disk, which is the only bridge to prep.
    on_disk = read_request(calc_dir)
    assert on_disk["stages"]["coarse"].get("execution", {}).get(
        "mpi_np") == 8, ("Save said it wrote, and the file does not carry "
                         "it: " + json.dumps(on_disk["stages"]))

    # ── PREVIEW ENABLES PREP, AND NOT THE OTHER WAY ROUND ──────────────
    # The task's one Prep, its group ticked as the folder opens.
    box = ".ts-task-prep"
    prep_sel = (f"{box} .ts-prep button:has-text('Prep task here')")
    assert page.locator(prep_sel).first.is_disabled(), (
        "Prep was live before anything had been previewed")
    page.locator(f"{box} .ts-prep button:has-text('Preview task')") \
        .first.click()
    page.wait_for_selector(f"{box} .ts-emitted-line", timeout=30000)
    assert not page.locator(prep_sel).first.is_disabled(), (
        "a successful preview did not enable Prep")

    # ── A13: the block is the header the plan holds, line for line ─────
    lines = page.evaluate(
        "() => Array.from(document.querySelectorAll('.ts-emitted-line'))"
        " .map(n => n.textContent.trim())")
    assert "#SBATCH -n 8" in lines, (
        f"the preview lost the rank count: {lines}")

    # ── PREP, and read what it produced ────────────────────────────────
    page.locator(prep_sel).first.click()
    page.wait_for_function(
        "() => Array.from(document.querySelectorAll('.ts-prep-say'))"
        " .some(n => /Prepared for/.test(n.textContent))", timeout=60000)

    # THE STAGE'S FILES BY MOLBUILDER'S OWN NAMES (`support.road.stage_file`),
    # each asserted written.
    sbatch = stage_file(calc_dir, "coarse", ".sbatch").read_text()
    header = dict(
        (parts[1], " ".join(parts[2:]))
        for parts in (ln.split() for ln in sbatch.splitlines()
                      if ln.startswith("#SBATCH"))
        if len(parts) > 2)

    assert header.get("-n") == "8", (
        f"the card asked for 8 ranks; the header carries {header.get('-n')!r}")
    # EVERY LINE THE PREVIEW SHOWED IS THE ONE THE HEADER CARRIES.  A
    # preview once said `-c` was unset while the header took the config
    # default, which is the lie A13 forbids -- and only comparing the two
    # catches it.
    written = [ln.strip() for ln in sbatch.splitlines()
               if ln.startswith("#SBATCH")]
    assert lines == written, (
        f"the preview showed {lines} and the .sbatch carries {written}")

    # the deck and the run script came out too -- a folder you can run
    stage_file(calc_dir, "coarse", ".fdf")
    stage_file(calc_dir, "coarse", ".run.sh")



def test_an_edit_after_a_preview_holds_the_prep_it_previewed(
        page, app_at, isolated_projects_root_module):
    """`task-setup.md` § 2.3: while the page holds edits, Prep waits,
    saying why -- an edit by hand made after a Preview, one that does not
    parse among them, disables the write the Preview enabled, its reason the
    save-first sentence, rather than leaving it on to be refused when
    pressed.

    THE SILENT FAILURE (the review of 2.101.0, B2m): Prep's write button
    left on after a hand edit that did not parse, a click answered with
    *Save first*."""
    calc = _a_described_probe(isolated_projects_root_module / "prep_e2e_edit",
                              execution={"omp_threads": 1, "mpi_np": 2})
    task_setup_on(page, app_at, calc)
    picked_by_the_page(page)
    box = ".ts-task-prep"
    page.locator(f"{box} .ts-prep button:has-text('Preview task')").first.click()
    write = page.locator(f"{box} .ts-prep button:has-text('Prep task here')").first
    page.wait_for_function("(b) => !b.disabled", arg=write.element_handle(),
                           timeout=60000)
    edited_by_hand(page, "task", "{ not a description")
    # THE PAGE SAYS IT HOLDS EDITS -- its own flag -- and then:
    page.locator("#ts-dirty").wait_for(state="visible", timeout=20000)
    assert write.is_disabled(), "Prep's write left on after an edit"
    assert "Save first" in (write.get_attribute("title") or ""), (
        write.get_attribute("title"))

def test_the_wait_is_counted_and_a_lost_connection_is_not_a_lost_prep(
        page, app_at, isolated_projects_root_module):
    """`task-setup.md` § 11.1, § 11.2: Preview and Prep take a few seconds
    a click, and the busy cover -- what a person can read while it is up --
    counts them; a connection lost while the server prepares is said in
    words true either way, and the prep is written.  THE SILENT FAILURE
    (the user, 2026-12-05: "display correct waiting/counting sec so user
    knows to wait. And you also need to make sure lost connection or
    repeated clicking will not lead to breaking prep"): a page that sat
    still for seconds, and a dropped answer read as a failed prep."""
    from molbuilder.jobset import ledger
    calc = _a_described_probe(isolated_projects_root_module / "prep_e2e_lost",
                              execution={"omp_threads": 1, "mpi_np": 2})
    task_setup_on(page, app_at, calc)
    picked_by_the_page(page)
    box = ".ts-task-prep"
    route = "**/api/task-setup/prep"

    # THE PREVIEW HELD at the network until the cover has counted.
    held = []
    page.route(route, lambda r: held.append(r))
    page.locator(f"{box} .ts-prep button:has-text('Preview task')") \
        .first.click()
    page.wait_for_function(
        "() => { const m = document.querySelector('.page-busy-msg');"
        " return m && /^Previewing .*\u2026 [1-9]\\d* s$/"
        ".test(m.textContent); }", timeout=30000)
    held.pop().continue_()
    page.unroute(route)
    page.wait_for_function(
        "(sel) => Array.from(document.querySelectorAll(sel)).some("
        "b => /Prep task here/.test(b.textContent) && !b.disabled)",
        arg=f"{box} .ts-prep button", timeout=30000)

    # THE CONNECTION LOST while the server prepares: it gets the Prep and
    # answers; the page never hears the answer.
    def lost(r):
        r.fetch()
        r.abort()
    page.route(route, lost)
    page.locator(f"{box} .ts-prep button:has-text('Prep task here')") \
        .first.click()
    page.wait_for_function(
        "(sel) => Array.from(document.querySelectorAll(sel)).some("
        "n => /connection to the server was lost/.test(n.textContent)"
        " && /a Prep that reached it goes on there/.test(n.textContent)"
        " && /Reload the page/.test(n.textContent))",
        arg=f"{box} .ts-prep-say", timeout=60000)
    page.unroute(route)
    assert ("prep", "prepared") in [(e["verb"], e["decision"])
                                    for e in ledger.read(calc)], (
        "the server never prepared what the page asked")


#: WHERE THE RAIL, ITS COLUMN AND THE PANE ARE, in the window.
_RAIL_AND_PANE = """() => {
    const pane = document.querySelector('.app-body > .app-content');
    const rail = document.querySelector('.page-aside');
    const p = pane.getBoundingClientRect(), r = rail.getBoundingClientRect();
    return {pane_top: p.top, pane_bottom: p.bottom, rail_top: r.top,
            rail_bottom: r.bottom, rail_content: rail.scrollHeight,
            rail_h: r.height,
            column_bottom: rail.parentElement.getBoundingClientRect().bottom};
}"""

#: THE PANE AT ITS TOP, OR AT ITS END.
_PANE_AT = ("(end) => { const p = document.querySelector("
            "'.app-body > .app-content'); "
            "p.scrollTop = end ? p.scrollHeight : 0; }")


def test_the_whole_rail_stays_in_the_pane(page, app_at,
                                          isolated_projects_root_module):
    """`ui-contract.md` § 3.1: a page's rail fits the pane it sits in -- its
    room the pane's height less what lies below its column, less its `top`
    -- so all of it is on screen at the page's top and at its end, it fills
    that room when its cards are taller, and it follows a resize.  THE
    SILENT FAILURES (measured 2026-12-05 at 1280x800): a rail capped at the
    window's height, its last 192 px below the window's edge on Task setup,
    208 px on the Transport tab, its top cut off at the page's end; and a
    room measured before the page's cards loaded, kept too small."""
    calc = _a_described_probe(isolated_projects_root_module / "prep_e2e_rail",
                              execution={"omp_threads": 1, "mpi_np": 2})
    page.set_viewport_size({"width": 1280, "height": 800})
    task_setup_on(page, app_at, calc)
    picked_by_the_page(page)
    for where in ("task setup", "transport"):
        if where == "transport":
            page.set_viewport_size({"width": 1280, "height": 800})
            page.goto(f"{app_at}/transport-calculation")
            page.wait_for_selector(".page-aside", timeout=20000)
        for height in (800, 650):
            page.set_viewport_size({"width": 1280, "height": height})
            page.wait_for_timeout(500)
            said = f"{where} at {height} px"
            page.evaluate(_PANE_AT, False)
            page.wait_for_timeout(300)
            top = page.evaluate(_RAIL_AND_PANE)
            assert top["rail_content"] > top["rail_h"], (
                f"{said}: the rail is not taller than its room here, so "
                f"this proves nothing: {top}")
            assert top["rail_top"] >= top["pane_top"] - 0.5, (said, top)
            assert top["rail_bottom"] <= top["pane_bottom"] + 0.5, (said, top)
            page.evaluate(_PANE_AT, True)
            page.wait_for_timeout(300)
            end = page.evaluate(_RAIL_AND_PANE)
            # AT THE PAGE'S END the rail stands on its column's end, its top
            # its `top` (16 px) below the pane's: the whole room, used.
            assert abs(end["rail_bottom"] - end["column_bottom"]) <= 1, (
                said, end)
            assert abs(end["rail_top"] - (end["pane_top"] + 16)) <= 1, (
                said, end)


def test_the_tab_saves_the_folder_first_and_says_so(
        page, app_at, unprepped_dir):
    """`task-setup.md` § 11.1, `checkpointing.md` § 9: Prep task here saves
    the folder's state before it writes -- always, the note led by the time
    it was taken -- and the answer says so.  An unsaved edit is not in the
    files prep reads, so Prep refuses it first (§ 7a).  The group,
    prepared and never launched, is shown so when the folder opens again
    (`task-setup.md` § 11): its box unticked, so nothing is prepared until
    it is picked again, and its tab's lines are its launch (§ 11, *Each
    group's next step is always there*)."""
    from molbuilder.checkpoint import Repo
    from molbuilder.jobset.naming import stage_home
    from molbuilder.paths import attempt_dir
    from molbuilder.task import of as task_of
    calc = unprepped_dir
    # THE STAGE'S FOLDER, by the one door prep names it by.
    home = stage_home(calc, task_of(calc), "coarse").dir
    task_setup_on(page, app_at, calc)
    picked_by_the_page(page)
    box = ".ts-task-prep"
    preview = f"{box} .ts-prep button:has-text('Preview task')"
    prep_sel = f"{box} .ts-prep button:has-text('Prep task here')"

    def ready():
        page.locator(preview).first.click()
        page.wait_for_function(
            "(sel) => Array.from(document.querySelectorAll(sel)).some("
            "b => /Prep task here/.test(b.textContent) && !b.disabled)",
            arg=f"{box} .ts-prep button", timeout=30000)

    # AN UNSAVED EDIT IS NOT IN THE FILES PREP READS, so Preview and Prep
    # are disabled while the save bar says *edited*, saying why (§ 2.3,
    # § 7a, § 11.1), and nothing renders -- an edit of value (§ 8: a column
    # added), its spelling aside, made by hand in the page's editor.
    ready()
    original = file_text(page, "task")
    edited = json.loads(original)
    edited["varies"] = [*edited.get("varies", []), "mesh_cutoff"]
    edited_by_hand(page, "task", json.dumps(edited, indent=2) + "\n")
    page.wait_for_selector("#ts-dirty:not([hidden])", state="attached",
                           timeout=20000)
    page.wait_for_function(
        "(sel) => Array.from(document.querySelectorAll(sel)).some("
        "b => /Prep task here/.test(b.textContent) && b.disabled)",
        arg=f"{box} .ts-prep button", timeout=20000)
    page.wait_for_function(
        "() => Array.from(document.querySelectorAll('.ts-prep-say'))"
        " .some(n => /Save first/.test(n.textContent))", timeout=20000)
    assert page.locator(preview).first.is_disabled(), (
        "Preview is offered over an unsaved edit")
    assert page.locator(prep_sel).first.is_disabled(), (
        "Prep is offered over an unsaved edit")
    # ...AND THE PREVIEW answered before the edit wrote nothing: a preview is
    # prep's entry stopping before it writes (`job-system.md` § 5.0).
    assert not home.exists(), (
        "a Preview wrote the stage's folder: a preview writes nothing")
    held = page.query_selector(f"{box} .ts-prep")
    edited_by_hand(page, "task", original)
    # The edit put back: the save bar says nothing is edited, and the panels
    # drawn again from it hold no refusal.
    page.wait_for_selector("#ts-dirty", state="hidden", timeout=20000)
    page.wait_for_function("(n) => !n.isConnected", arg=held,
                           timeout=20000)
    page.wait_for_function(
        "() => !Array.from(document.querySelectorAll('.ts-prep-say'))"
        " .some(n => /Save first/.test(n.textContent))", timeout=20000)

    # PREP: the folder saved first, then prepared -- and said
    ready()
    page.locator(prep_sel).first.click()
    page.wait_for_function(
        "() => Array.from(document.querySelectorAll('.ts-prep-say'))"
        " .some(n => /Prepared for/.test(n.textContent))", timeout=60000)
    said = page.eval_on_selector_all(
        f"{box} .ts-prep-answer-line", "els => els.map(e => e.textContent)")
    assert any(t.startswith("the folder's state was saved first:")
               for t in said), said
    notes = [x.note for x in Repo(str(calc)).states()]
    assert re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} · before "
                    r"prep task group 1 \(coarse\)$", notes[0]), notes
    assert attempt_dir(home, 0).is_dir()

    # PREPARED, NEVER LAUNCHED: the folder opened again says so, ticks
    # nothing -- a Prep again is a group picked -- and gives its launch
    task_setup_on(page, app_at, calc)
    page.wait_for_function(
        "(sel) => Array.from(document.querySelectorAll(sel)).some("
        "n => /prepared, never launched/.test(n.textContent))",
        arg=f"{box} .ts-plan-detail", timeout=30000)
    assert not page.locator(f"{box} input[type=checkbox]").first.is_checked()
    assert page.locator(prep_sel).count() == 0, (
        "a prepared group was ticked for a Prep nobody asked for")
    lines = [ln for b in _commands_shown(page) for ln in b.splitlines()]
    assert not [ln for ln in lines
                if " prep task --group 1 " in ln + " "], lines
    assert [ln for ln in lines if " launch task --group 1 " in ln + " "], \
        lines


def test_a_stage_with_no_axes_says_to_state_them(
        page, app_at, calc_dir):
    """`generator.md` § 4.3a, on this door too: a benchmark states its grid,
    so the measure block says so, beside its Prep bench button."""
    task_setup_on(page, app_at, calc_dir)
    panel = "[id^=ts-steppanel]"
    page.wait_for_selector(f"{panel} .ts-prep", state="attached",
                           timeout=20000)
    hints = page.eval_on_selector_all(
        "p.hint", "els => els.map(e => e.textContent).join('\\n')")
    assert "what it tries is stated in What to measure" in hints, hints
    assert page.locator(
        f"{panel} .ts-prep button:has-text('Prep bench here')").count(), (
        "no Prep bench button on a stage with no declared axes")


def test_a_description_prep_bench_refuses_offers_no_measure_step(
        page, app_at, isolated_projects_root_module):
    """The Measure step is offered exactly where `prep bench` takes the
    description: a PySCF one it refuses ("Benchmarks measure SIESTA runs
    SIESTA today"), so its stage panel teaches the run and no bench -- the
    folder answer's `bench_refusal`, the entry's own words (found by review,
    2026-09-29: the block showed on every PySCF and transport stage)."""
    d = _described_h2(isolated_projects_root_module / "prep_pyscf", "pyscf",
                      engine="pyscf")
    task_setup_on(page, app_at, d)
    panel = "[id^=ts-steppanel]"
    page.wait_for_selector(
        ".ts-task-prep .ts-prep button:has-text('Prep task here')",
        state="attached", timeout=20000)
    hints = page.eval_on_selector_all(
        "p.hint", "els => els.map(e => e.textContent).join('\\n')")
    assert "Measure a stage" not in hints, hints
    assert not page.locator(
        f"{panel} .ts-prep button:has-text('Prep bench here')").count()


@pytest.fixture(scope="module")
def filled_dir(isolated_projects_root_module):
    """A calculation that ALREADY states a run condition, at both levels.

    The point of the fixture is that nothing here is typed by the test: the
    values are on disk before the page opens, which is the state a person is
    in every time they come back to a folder.
    """
    d = _described_h2(isolated_projects_root_module / "prep_filled", "filled",
                      coarse={"mesh_cutoff": 200})
    # THE THREE ROW STATES, one of each, arranged on purpose
    # (`task-setup.md` § 6.2b):
    #   `omp_threads`  chosen    -- this rung says 4
    #   `mpi_np`       inherited -- only the calculation-wide block says 16
    #   `time`         chosen    -- a LANE ASK, this run's own
    #                               (`job-request.md` § 3.2a)
    # and `allocation` beside them, which is a different block for a
    # different question (§ 7).
    req = read_request(d)
    req["execution"] = {"mpi_np": 16}
    req["allocation"] = {"time": "0-04:00:00", "mem": "16G",
                         "domain": "debug"}
    req["stages"] = {"coarse": {"group": 1, "execution": {
        "omp_threads": 4, "time": "2-00:00:00"}}}
    write_request(d, req)
    yield d


@pytest.fixture
def filled_dir_put_back(filled_dir):
    """`filled_dir` for a test that writes its job request -- the page's
    Save, or a person's editor -- its request put back as the fixture left
    it once the test ends, so the module's other tests read the folder
    `filled_dir` made."""
    kept = read_request(filled_dir)
    yield filled_dir
    write_request(filled_dir, kept)


@pytest.fixture(scope="module")
def binding_dir(isolated_projects_root_module):
    """A described calculation that says nothing about the GPU binding --
    its own folder, so what the test saves reaches no other test."""
    return _described_h2(isolated_projects_root_module / "prep_binding",
                         "binding")


def _saved_allocation(where, ok, timeout=20.0):
    """The job request's `allocation`, once a save has made ``ok`` true of
    it -- what the page wrote is the file, so the file is what is waited
    on."""
    import time
    end = time.monotonic() + timeout
    while True:
        alloc = read_request(where).get("allocation", {})
        if ok(alloc) or time.monotonic() > end:
            return alloc
        time.sleep(0.1)


def test_the_gpu_binding_box_writes_the_switch(page, app_at,
                                               binding_dir):
    """`execution/gpu.md` G9, from the page's side: the queue card's GPU
    binding box writes `allocation.gpu_binding` -- unticked writes `false`,
    ticked again removes it, since ticked is the rule.  The card writes the
    whole `allocation` block, so a switch it did not carry it would erase.
    This is the page's half; what a prep makes of the switch is the GPU
    contract's table (`test_gpu_contract.py`)."""
    task_setup_on(page, app_at, binding_dir)
    box = "#ts-ask-gpu-binding"
    picked_by_the_page(page)
    page.wait_for_selector(box, state="visible", timeout=20000)
    assert page.is_checked(box), "ticked is the rule: the binding is sent"

    page.uncheck(box)
    page.click("#ts-save")
    alloc = _saved_allocation(binding_dir,
                              lambda a: a.get("gpu_binding") is False)
    assert alloc.get("gpu_binding") is False, alloc

    # THE SAVE ENDED FIRST: it re-reads the folder under the cover, and a
    # box the re-read repaints from the file reads ticked midway -- reset,
    # then painted -- so `check` would find it ticked, click nothing, and
    # the paint untick it.
    page_free(page)
    page.check(box)
    page.click("#ts-save")
    alloc = _saved_allocation(binding_dir, lambda a: "gpu_binding" not in a)
    assert "gpu_binding" not in alloc, (
        "ticked is the rule, so ticking again writes nothing: " + repr(alloc))


def test_the_queue_the_request_names_stays_through_a_machine_and_an_ask(
        page, app_at, isolated_projects_root_module):
    """`task-setup.md` § 6.1a: the queue the job request names is the job
    request's -- a machine chosen changes what the queue card offers, never
    what the request says, and a queue that machine does not list is shown
    as stated, with that said.

    THE SILENT FAILURE (the 2.27.0 review): the machine choice cleared the
    stated queue, and the next ask edit wrote `allocation` without it --
    saved, and refused at prep on the cluster as a queue stated nowhere.

    MUTATION THIS MUST FAIL AGAINST: the queue cleared where the chosen
    machine does not list it (`renderQueues`)."""
    from conftest import write_machine_record
    from molbuilder.scheduler import Domain, Topology
    d = _a_described_probe(isolated_projects_root_module / "prep_queue")
    # THIS MACHINE LISTS ANOTHER QUEUE: the request's `public` is not one.
    write_machine_record(
        scheduler=SLURM, topology=Topology(sockets=2, cores_per_socket=32),
        domains=[Domain(name="general", partition="general", qos="public",
                        max_time="1-00:00:00")])
    task_setup_on(page, app_at, d)
    mem = "#ts-ask-mem"
    picked_by_the_page(page)
    page.wait_for_selector(mem, state="visible", timeout=20000)
    said = page.text_content("#ts-queue-needs")
    assert ("The job request names the queue public, which" in said
            and "does not list; it stays as stated" in said), said
    committed(page, mem, "16G")
    page_free(page)
    page.click("#ts-save")
    alloc = _saved_allocation(d, lambda a: a.get("mem") == "16G")
    assert alloc == {"domain": "public", "time": "0-04:00:00",
                     "mem": "16G"}, alloc


def test_the_benchmark_states_its_own_queue_and_time_limit(
        page, app_at, isolated_projects_root_module):
    """`task-setup.md` § 6.2c, `job-request.md` § 3.4a: *What to measure*
    holds the benchmark's own queue and time limit -- each blank naming the
    queue card's -- and a person who picks a short queue and types an hour
    there saves `bench_allocation`, the queue card's `allocation` left as
    it was (the person, 2026-12-18: the benchmark "intended to be shorter
    and run on a queue that is typically aimed at this purpose").

    THE SILENT FAILURE (to 2.111.4): the benchmark had no queue or time
    limit of its own on the page -- it took the queue card's, the run's."""
    from conftest import write_machine_record
    from molbuilder.scheduler import Domain, Topology
    d = _a_described_probe(isolated_projects_root_module / "prep_bench_queue")
    write_machine_record(
        scheduler=SLURM, topology=Topology(sockets=2, cores_per_socket=32),
        domains=[Domain(name="public", partition="public", qos="public",
                        max_time="7-00:00:00"),
                 Domain(name="htc", partition="htc", qos="public",
                        max_time="0-04:00:00")])
    task_setup_on(page, app_at, d)
    picked_by_the_page(page)
    page.wait_for_selector("#ts-bench-time", state="visible", timeout=20000)
    # EACH BLANK NAMES THE QUEUE CARD'S.
    assert page.get_attribute("#ts-bench-time", "placeholder") == (
        "0-04:00:00 (the queue card)")
    blank = page.evaluate(
        "() => document.getElementById('ts-bench-domain').options[0].text")
    assert blank == "public (the queue card)", blank
    page.select_option("#ts-bench-domain", "htc")
    page_free(page)
    committed(page, "#ts-bench-time", "1h")
    page_free(page)
    page.click("#ts-save")
    import time
    end = time.monotonic() + 20.0
    while (read_request(d).get("bench_allocation") is None
           and time.monotonic() < end):
        time.sleep(0.1)
    saved = read_request(d)
    assert saved.get("bench_allocation") == {"domain": "htc",
                                             "time": "0-01:00:00"}, saved
    assert saved["allocation"] == {"domain": "public", "time": "0-04:00:00",
                                   "mem": "8G"}, saved
    # ...AND DRAWN BACK FROM THE FILE when the folder is opened again.
    task_setup_on(page, app_at, d)
    picked_by_the_page(page)
    page.wait_for_function(
        "() => { const t = document.getElementById('ts-bench-time');"
        " return t && !t.closest('[hidden]') && t.value === '0-01:00:00'; }",
        timeout=20000)
    assert page.input_value("#ts-bench-domain") == "htc"


def test_a_value_put_back_on_a_card_is_no_edit(page, app_at,
                                                filled_dir):
    """`task-setup.md` § 8: an edit is a change of value -- a value changed
    on a card and put back leaves the page holding no edit, Save held.

    THE SILENT FAILURE (the 2.33.0 review): the card wrote its block back in
    its own key order, the page counted the text as an edit, Save answered
    *nothing to save*, and Preview refused with *Save first* until the page
    was loaded again.

    MUTATION THIS MUST FAIL AGAINST: `edited()` comparing the buffers'
    text."""
    task_setup_on(page, app_at, filled_dir)
    mem = "#ts-ask-mem"
    picked_by_the_page(page)
    page.wait_for_selector(mem, state="visible", timeout=20000)
    held = "() => document.getElementById('ts-save').disabled"
    assert page.evaluate(held), "the folder as it lies holds no edit"
    for value in ("32G", "16G"):                 # changed, and put back
        committed(page, mem, value)
        page_free(page)
    page.wait_for_function(held, timeout=20000)
    assert page.evaluate(
        "() => document.getElementById('ts-dirty').hidden"), (
        "the page still says edited with the folder's own values on it")


def _rows(page):
    """Every row of the run card on show, as {name: {kind, value,
    placeholder}} -- the open tab's, a group's or *every stage*."""
    return page.evaluate(
        "() => { const out = {};"
        " for (const r of document.querySelectorAll("
        "      '.ts-next-step:not([hidden]) .ts-runcard .ts-row')) {"
        "   const n = r.querySelector('.ts-row-name');"
        "   const i = r.querySelector('.ts-runval');"
        "   if (!n || !i) continue;"
        "   const name = r.getAttribute('data-setting') || '';"
        "   out[name.trim()] = { kind: r.getAttribute('data-kind'),"
        "     value: i.value,"
        "     placeholder: i.tagName === 'SELECT' ? i.options[0].text"
        "                                         : i.placeholder || '',"
        "     note: (r.querySelector('.ts-row-note') || {}).textContent || '',"
        "     drop: !!r.querySelector(':scope > .ts-rowbtn-drop') };"
        " } return out; }")


def test_a_folder_opens_showing_what_it_already_states(
        page, app_at, filled_dir):
    """**Coming back to a folder is a LOAD, and it shows what the file says**
    (`task-setup.md` § 2.1, § 9's *open a folder* row).

    The page holds no state of its own, so everything on screen has to come
    back out of the files -- and § 6.2b's three row states are how the card
    says WHICH of the job request's two `execution` blocks answered each
    row.

    **The empty field on an inherited row is the load-bearing half.** Filling
    it with the merged value would make blank unreachable: clearing writes
    this rung's own block, so with nothing there it writes nothing and the
    field snaps back.

    **What came over is drawn by the kind's entry** (`task-setup.md` § 3,
    2.65.0): *"a cited slot's row where the kind cites one, each carried
    field's row where the kind carries it …, a structure pair where the
    description names one"*.  An optimization cites no slot and carries no
    field, so its card is its identity and its structure's formula and atom
    count.  THE SILENT FAILURE: a row drawn for a slot or a field this kind
    has not, standing empty (*—*) on the card, or the structure's formula
    and atom count not drawn from the folder answer.
    """
    task_setup_on(page, app_at, filled_dir)
    # WHAT CAME OVER, every row with what the folder states for it.
    page.wait_for_selector("#ts-facts > div", state="attached",
                           timeout=20000)
    facts = dict(page.eval_on_selector_all(
        "#ts-facts > div",
        "ds => ds.map(d => [d.querySelector('dt').textContent,"
        "                   d.querySelector('dd').textContent])"))
    assert facts.get("Formula") == "H2" and facts.get("Atoms") == "2", facts
    assert not [k for k, v in facts.items() if v.strip() in ("", "—")], (
        "What came over drew a row this calculation states nothing for -- a "
        f"slot or a field its kind has not: {facts}")
    page.wait_for_selector(".ts-runcard .ts-row", timeout=20000)
    rows = _rows(page)

    assert set(rows) >= {"mpi_np", "omp_threads", "time"}, (
        "a stated value produced no row -- the card cannot show what the "
        f"file says: {rows}")

    # CHOSEN: this rung's own value, in the field.
    assert rows["omp_threads"]["kind"] == "chosen", rows["omp_threads"]
    assert rows["omp_threads"]["value"] == "4", rows["omp_threads"]

    # INHERITED: field EMPTY, the calculation-wide value in the placeholder,
    # marked so you can tell it from something you typed.
    assert rows["mpi_np"]["kind"] == "inherited", rows["mpi_np"]
    assert rows["mpi_np"]["value"] == "", (
        "an inherited row filled its field, so blank cannot be "
        f"reached: {rows['mpi_np']}")
    assert "16" in rows["mpi_np"]["placeholder"], rows["mpi_np"]
    assert "every stage" in rows["mpi_np"]["placeholder"], rows["mpi_np"]
    # ...or the item's DEFAULT, for a row no card states: the GPU switch,
    # a run setting on every card, which the run takes from the catalogue
    # (`job-request.md` § 4) -- never "not stated", which says prep will
    # refuse it (measured 2026-10-12: the diagonaliser read so).
    assert rows["use_gpu"]["kind"] == "inherited", rows["use_gpu"]
    # ...in the words every form uses, a switch *on* or *off*
    # (`task-setup.md` § 5.2, 2.68.1).
    assert rows["use_gpu"]["placeholder"] == "\u2014 off (default)", (
        rows["use_gpu"])
    # AN UNSTATED ROW SAYS ITS BLANK in the setting's own words (`null_label`,
    # `task-setup.md` § 6.2b): the memory cap's, no cap -- never "not
    # stated", which says prep will refuse it -- the row still unstated.
    # ...a select's blank option as a text box's placeholder: the ranks'
    # split, worked out from the run.
    from molbuilder.template import catalogue, one
    for name in ("max_memory_mb", "parallel_over_k"):
        said = one(catalogue(), name, engine="siesta").null_label
        assert (rows[name]["kind"], rows[name]["placeholder"]) == (
            "unstated", "\u2014 " + said), rows[name]

    # A LANE ASK is an ordinary chosen row -- `time` is the RUN's own, and
    # `allocation.time` beside it the calculation's, and the bench's where
    # What to measure states none (`job-request.md` § 3.2a, § 3.4a).  They are different fields and both are
    # stated.
    assert rows["time"]["kind"] == "chosen", rows["time"]
    assert rows["time"]["value"] == "2-00:00:00", rows["time"]
    ask = page.evaluate(
        "() => (document.getElementById('ts-ask-time') || {}).value || ''")
    assert ask == "0-04:00:00", (
        "the queue card lost the calculation's own wall clock, or read the "
        f"run's: {ask!r}")

    # `mem` HAS NO SECOND HOME and must not be offerable on the run card
    # (`job-request.md` § 3.2a; `task-setup.md` § 6.2b).
    offered = page.evaluate(
        "() => Array.from("
        "  document.querySelectorAll('.ts-runcard select.ts-pick option'))"
        " .map(o => o.value).filter(Boolean)")
    assert "mem" not in offered, (
        "the run card offered `mem`, which job-request.md § 3.2a keeps out "
        "of `execution` on purpose -- a trial and a run hold about the same "
        "memory")


def test_the_every_stage_card_writes_the_calculations_own_card(
        page, app_at, isolated_projects_root_module):
    """`task-setup.md` § 6.2b: the calculation-wide run card is written by
    the run card's *every stage* view -- the job request's `execution`,
    never a stage's own card -- and a group's card shows it behind its
    blank field, marked *(every stage)*.

    THE SILENT FAILURE: the view writing the stages' own cards, so every
    rung seems to run at a value that only the stages of that day do, and
    a stage added later runs without it.

    MUTATION THIS MUST FAIL AGAINST: the view's writes going to the
    members' own cards."""
    calc = _a_described_probe(isolated_projects_root_module / "every_stage")
    task_setup_on(page, app_at, calc)
    page.click("#ts-groups .ts-steptab[data-tab='every']")
    field = (".ts-next-step:not([hidden]) .ts-runcard "
             "[aria-label='value for OMP threads per rank']")
    page.wait_for_selector(field, timeout=20000)
    committed(page, field, "3")
    wait_for_file(page, "request", '"omp_threads": 3')
    request = json.loads(file_text(page, "request"))
    assert request["execution"]["omp_threads"] == 3, request
    assert "execution" not in request["stages"]["coarse"], request
    # ...and the group's card shows it behind its blank field.
    page.click("#ts-groups .ts-steptab[data-tab='1']")
    row = _rows(page)["omp_threads"]
    assert row["kind"] == "inherited" and row["value"] == "", row
    assert "3 (every stage)" in row["placeholder"], row


def test_what_you_typed_is_still_there_when_you_come_back(
        page, app_at, filled_dir_put_back, calc_dir):
    """**Persistency is the files, and nothing else** (§ 7a).

    There is no page-level store to remember a form: the value is written to
    the file by Save, and the file is what the page reads on the way back in.
    So the file is changed under the page once it is saved, and again while
    another folder is open -- as a person's editor changes it -- and each of
    the three ways of coming back -- another tab, a full reload, and the
    folder opened again by the sidebar's rows, with no reload between --
    shows the file's value, never the one the page last held.

    MUTATION THIS MUST FAIL AGAINST: the card restored from a store of the
    page's own (it would show 6) -- or, across the folder change, from what
    the page kept of the folder (it would show 7).
    """
    filled_dir = filled_dir_put_back
    task_setup_on(page, app_at, filled_dir)
    sel = '.ts-runcard input[aria-label="value for OMP threads per rank"]'
    page.wait_for_selector(sel, timeout=20000)

    committed(page, sel, "6")
    page.click("#ts-save")
    page.wait_for_function(
        "() => { const n = document.getElementById('ts-save-said');"
        " return n && !n.hidden && /Saved/.test(n.textContent); }",
        timeout=20000)

    on_disk = read_request(filled_dir)
    assert on_disk["stages"]["coarse"]["execution"]["omp_threads"] == 6, \
        on_disk
    # THE FILE CHANGED UNDER THE PAGE, as a person's editor changes it.
    on_disk["stages"]["coarse"]["execution"]["omp_threads"] = 7
    write_request(filled_dir, on_disk)

    # 1 -- away to another tab, and back.
    page.goto(f"{app_at}/molbuilder")
    page.wait_for_load_state("domcontentloaded")
    task_setup_on(page, app_at, filled_dir)
    page.wait_for_selector(".ts-runcard .ts-row", timeout=20000)
    assert _rows(page)["omp_threads"]["value"] == "7", (
        "leaving the tab and coming back did not read the file")

    # 2 -- a full reload of this tab.
    page.reload()
    unfold(page, "ts-groups-card")     # a page loaded anew folds its cards
    page.wait_for_selector(".ts-runcard .ts-row", timeout=20000)
    assert _rows(page)["omp_threads"]["value"] == "7", (
        "a page reload did not read the file")

    # 3 -- another folder opened BY THE SIDEBAR'S ROWS, then this one
    # again: no reload between, so what the page keeps across a folder
    # change is what is asked -- the file changed again while the other
    # folder is shown, and the page last held 7.
    walk_to(page, calc_dir)
    wait_for_file(page, "task", '"probe_H2"')
    on_disk["stages"]["coarse"]["execution"]["omp_threads"] = 8
    write_request(filled_dir, on_disk)
    walk_to(page, filled_dir)
    unfold(page, "ts-groups-card")     # a folder opened anew folds its cards
    page.wait_for_selector(".ts-runcard .ts-row", timeout=20000)
    assert _rows(page)["omp_threads"]["value"] == "8", (
        "re-opening the folder did not read the file")


def test_a_row_has_a_remove_button_only_where_its_blank_cannot_remove_it(
        page, app_at, filled_dir):
    """§ 6.2b *(user, 2026-10-12: "i clicked "x" and it stayed, just the
    value being cleared")*: a row that stands -- a launch row, one the
    calculation states -- has no ×, its blank clears it; a row added by
    *+ Add setting* and not filled has one, and it removes the row: the
    run's own queue, `domain`, which no card of this folder states.

    MUTATIONS THIS MUST FAIL AGAINST: a × on every row (the standing rows
    carry one that can only clear); the added row's × not removing it."""
    task_setup_on(page, app_at, filled_dir)
    page.wait_for_selector(".ts-runcard .ts-row", timeout=20000)
    rows = _rows(page)
    assert {"mpi_np", "omp_threads", "time", "use_gpu"} <= set(rows), rows
    assert not [n for n, r in rows.items() if r["drop"]], (
        "a standing row carries a × that can only clear it: " + repr(rows))

    _add_a_run_setting(page, "domain")
    field = '.ts-runcard [aria-label="value for queue for this run"]'
    page.wait_for_selector(field, timeout=10000)
    assert _rows(page)["domain"]["drop"], "the added row has no ×"
    page.click(".ts-runcard .ts-row:has([aria-label=\"value for "
               "queue for this run\"]) > .ts-rowbtn-drop")
    page.wait_for_selector(field, state="detached", timeout=10000)


def test_a_row_added_on_one_folder_does_not_follow_you_to_the_next(
        page, app_at, filled_dir, calc_dir):
    """**§ 2.1: the page holds no state of its own** -- *"no in-progress
    buffer that outlives a directory change"*, and § 9: opening a folder is a
    **load, not a merge**.

    A row put on the card by *+ Add setting* is the sharpest case, because it
    is the one thing on this card that is NOT in the file yet: it exists only
    as a row waiting for a value.  Carried across a folder change it would
    show the next calculation asking for something nobody asked it for.
    """
    task_setup_on(page, app_at, filled_dir)
    page.wait_for_selector(".ts-runcard select.ts-pick", timeout=20000)
    _add_a_run_setting(page, "domain")
    page.wait_for_function(
        "() => !!document.querySelector("
        "  '.ts-runcard [aria-label=\"value for queue for this run\"]')",
        timeout=10000)

    # ...now switch folders BY THE SIDEBAR'S ROWS, without a reload -- a
    # reload would rebuild the page and prove nothing about state that
    # outlives a directory change.
    walk_to(page, calc_dir)
    # WAIT ON A POSITIVE SIGNAL -- the editor showing the OTHER
    # calculation's id -- not on the absence of the row, which is the thing
    # being asserted.  The old card stays in the DOM until the new folder's
    # description has been read, so a bare `.ts-runcard` selector matches
    # the card that is on its way out.
    wait_for_file(page, "task", '"probe_H2"')
    unfold(page, "ts-groups-card")     # a folder opened anew folds its cards
    page.wait_for_selector(".ts-runcard", timeout=20000)

    assert "domain" not in _rows(page), (
        "a row added on the previous folder followed the page into this "
        "one -- § 2.1's 'no in-progress buffer that outlives a directory "
        "change'")


def test_a_folder_with_no_description_shows_no_plan_from_the_last(
        page, app_at, filled_dir, isolated_projects_root_module):
    """**§ 2.1, for the two side cards**: the prep plan and the list of files
    a prep writes belong to the folder that painted them.

    Moving to a folder with no description -- or only a hand-over -- reset
    every other card and left these two showing the previous calculation's
    rungs and filenames (found on the dev server, 2026-09-25: a hand-over
    for a junction listed `water-pyscf_initial.xyz`).
    """
    empty = isolated_projects_root_module / "prep_e2e" / "optimization" / "none"
    empty.mkdir(parents=True, exist_ok=True)
    task_setup_on(page, app_at, filled_dir)
    page.wait_for_selector("#ts-plan:not([hidden])", timeout=20000)
    page.wait_for_selector("#ts-written-card:not([hidden])", timeout=20000)

    # Switch BY THE SIDEBAR'S ROWS, and wait on the new folder's own
    # sentence -- a positive signal, not the absence being asserted.
    walk_to(page, empty)
    page.wait_for_function(
        "() => /No description here yet/.test(document.body.textContent)",
        timeout=20000)
    assert page.locator("#ts-plan").is_hidden(), (
        "the previous folder's prep plan is still on screen")
    assert page.locator("#ts-written-card").is_hidden(), (
        "the previous folder's file list is still on screen")


def _pick_first(page, select_id):
    """Choose the first offered option of a picker, as a person picks it --
    whatever the server offered, since the row is about the fence, not the
    choice."""
    page.wait_for_function(
        f"() => {{ const s = document.getElementById('{select_id}');"
        f" return !!s && Array.from(s.options).some(o => o.value); }}",
        timeout=20000)
    first = page.evaluate(
        f"() => Array.from(document.getElementById('{select_id}').options)"
        f"  .find(o => o.value).value")
    page.select_option(f"#{select_id}", first)


def _edit_a_stage_cell(page):
    sel = '.ts-cell[aria-label="coarse Real-space grid cutoff"]'
    page.wait_for_selector(sel, timeout=20000)
    committed(page, sel, "250")


def _add_a_column(page):
    _pick_first(page, "ts-add-col")
    page.click("#ts-add-col-go")


def _add_a_bench_point(page):
    # AS A PERSON ADDS ONE (`task-setup.md` § 6.2a): the pick offers the
    # setting's value in force in the box, and a setting with none is typed
    # its first point -- never a number the page invents.
    _pick_first(page, "ts-add-setting")
    if not page.input_value("#ts-add-setting-value").strip():
        page.fill("#ts-add-setting-value", "1")
    page.click("#ts-add-setting-go")


def _add_a_stage(page):
    page.click("#ts-add-stage")


def _ask_another_wall_time(page):
    committed(page, "#ts-ask-time", "0-05:00:00")


#: The card edits beside the run card's value, a row each (`task-setup.md`
#: § 7a): the stage table's and the bench's leave by `commitEdit`, the queue
#: card's by `applyBlockToDoc` -- both through the fence, so nothing else on
#: the page can start while one writes.  Made after
#: the save and never saved, so the folder on disk stays as that save left it.
_CARD_EDITS = (
    ("a stage cell", _edit_a_stage_cell),
    ("a stage added", _add_a_stage),
    ("a column added", _add_a_column),
    ("a bench point added", _add_a_bench_point),
    ("the queue card's wall time", _ask_another_wall_time),
)


def test_a_parameter_write_and_a_save_BLOCK_THE_WINDOW(
        page, app_at, filled_dir_put_back):
    """`ui-contract.md` § 10 — **one cover for every heavy click**, and a
    card edit is one.

    A card edit is three writes that must land together: this rung's
    `execution` in the model, the editor buffer that Save posts, and the
    panels rendered from both. While that was merely *fast*, a second edit
    arriving inside it interleaved — type a memory value, blur, click
    "+ Add stage" straight away, and the block the first was writing was
    gone.

    **How fast is fast enough is the wrong question.** The framework already
    has a barrier that covers the whole window, so the write takes it and
    the question does not arise *(user, 2026-09-02: "before the parameter is
    ready or persistently saved, the user can't do anything … what the fuck
    do you care about half a second")*.  A run-card value and the save are
    taken first -- the value reaches disk, which is the point of blocking at
    all -- then every other kind of card edit (`_CARD_EDITS`).

    Recorded rather than raced: catching the cover mid-flight is a
    stopwatch test and would be flaky. What is asserted is the property §
    10 states — the operation **claims**, and it **releases in a finally**,
    so the window is never left covered.
    """
    filled_dir = filled_dir_put_back
    task_setup_on(page, app_at, filled_dir)
    sel = '.ts-runcard input[aria-label="value for OMP threads per rank"]'
    page.wait_for_selector(sel, timeout=20000)

    # Record every claim/release without changing what they do.
    page.evaluate(
        "() => { const f = window.molbuilder.pageBusy;"
        "  window.__fence = [];"
        "  const c = f.claim.bind(f), r = f.release.bind(f);"
        "  f.claim = (reason, cx) => { window.__fence.push(['claim', reason]);"
        "                              return c(reason, cx); };"
        "  f.release = () => { window.__fence.push(['release', null]);"
        "                      return r(); }; }")

    # Each edit claims in its own handler, before its first `await`, so the
    # claim is recorded when the action returns; waiting for the fence to be
    # DOWN then waits out the write -- and an edit that never claimed is
    # down at once, and said so below by name.
    def fenced(act):
        page.evaluate("() => { window.__fence.length = 0; }")
        act()
        page.wait_for_function(
            "() => !window.molbuilder.pageBusy.isClaimed()", timeout=30000)
        return page.evaluate("() => window.__fence.slice()")

    def run_card_value():
        committed(page, sel, "3")

    logs = [("a run-card value", fenced(run_card_value))]
    # WAIT FOR THE FENCE, not for the message.  The confirmation is said
    # BEFORE the folder is re-read (`task-setup.md` § 7a, rule 3: a message
    # about the write belongs to the write), and the re-read is inside the
    # operation -- so "Saved" appears while the window is still, correctly,
    # covered.  Sampling on the message caught the save mid-flight and read
    # as a stuck cover.
    logs.append(("a save", fenced(lambda: page.click("#ts-save"))))
    assert page.evaluate(
        "() => { const n = document.getElementById('ts-save-said');"
        " return !!n && !n.hidden && /Saved/.test(n.textContent); }"), (
        "the save finished without saying so")
    # The value reached disk, which is the point of blocking at all.
    on_disk = read_request(filled_dir)
    assert on_disk["stages"]["coarse"]["execution"]["omp_threads"] == 3, \
        on_disk

    for what, act in _CARD_EDITS:
        logs.append((what, fenced(lambda: act(page))))

    for what, log in logs:
        kinds = [e[0] for e in log]
        assert "claim" in kinds, (
            f"{what} did not cover the window -- everything else on the page "
            f"stayed clickable while it ran: {log}")
        assert kinds.count("claim") == kinds.count("release"), (
            f"{what} left the window covered: {log}")
        reason = next(e[1] for e in log if e[0] == "claim")
        assert reason and reason.strip(), (
            f"{what} covered the window with no reason shown: {log}")

    # And the fence is DOWN afterwards -- no stuck cover.
    assert page.evaluate("() => window.molbuilder.pageBusy.isClaimed()") is False


#: A field the person types a value into, and the value, a row each: a
#: run card's, a stage table's cell and name, the queue card's -- each a
#: write under the page-wide fence when the value changes (`task-setup.md`
#: § 7a).
_TABBED_FIELDS = (
    ("a run-card value",
     '.ts-next-step:not([hidden]) .ts-runcard input[aria-label="value for '
     'OMP threads per rank"]', "3"),
    ("a stage cell", '.ts-cell[aria-label="coarse Real-space grid cutoff"]', "250"),
    # A WRITE THAT WAITS ON NOTHING: the table drawn again inside the change
    # would take out the control Tab is going to.
    ("a stage's name", '.ts-cell[aria-label="stage 1 name"]', "renamed"),
    ("the queue card's wall time", "#ts-ask-time", "0-05:00:00"),
)


def _where_focus_is(page):
    """The control holding focus, by its id, or its name with none --
    ``None`` on the page's body."""
    return page.evaluate(
        "() => { const a = document.activeElement;"
        " return (!a || a === document.body) ? null"
        "   : (a.id || a.getAttribute('aria-label')"
        "      || a.textContent.trim()); }")


#: ...and left by a click into another control, a row each: the field's
#: write draws the control clicked again -- the run cards after the queue
#: card's, the stage's row after its rename.
_CLICKED_AWAY = (
    ("the queue card's wall time, then a run card's field",
     "#ts-ask-time", "0-05:00:00",
     '.ts-next-step:not([hidden]) .ts-runcard input[aria-label="value for '
     'OMP threads per rank"]'),
    ("a stage's name, then its own row's cell",
     '.ts-cell[aria-label="stage 1 name"]', "renamed",
     '.ts-cell[aria-label="coarse Real-space grid cutoff"]'),
)


@pytest.mark.parametrize("what,field,value,clicked", _CLICKED_AWAY,
                         ids=[r[0] for r in _CLICKED_AWAY])
def test_a_value_typed_and_a_click_land_where_the_click_goes(
        page, app_at, filled_dir, what, field, value, clicked):
    """`ui-contract.md` § 10: a click into another control while a write
    runs lands there -- found again after the write's redraw, which waits
    for the click's event to finish.

    THE SILENT FAILURE: the redraw inside the event takes out the control
    clicked, and the browser drops the click's focus -- the person on the
    page's body, or back in the field they left.  Never saved."""
    task_setup_on(page, app_at, filled_dir)
    target = page.locator(clicked).first
    target.wait_for(state="visible", timeout=20000)
    target.click()
    goes = _where_focus_is(page)
    assert goes, f"{what}: a click with nothing written left the body"
    box = page.locator(field).first
    box.click()
    box.fill(value)
    page.locator(clicked).first.click()
    page.wait_for_function("() => !window.molbuilder.pageBusy.isClaimed()",
                           timeout=30000)
    page.wait_for_timeout(800)
    assert _where_focus_is(page) == goes, (
        f"{what}: a value typed and a click left focus on "
        f"{_where_focus_is(page)!r}, not on {goes!r}")


@pytest.mark.parametrize("what,field,value", _TABBED_FIELDS,
                         ids=[r[0] for r in _TABBED_FIELDS])
def test_a_value_typed_and_tab_land_where_tab_goes(
        page, app_at, filled_dir, what, field, value):
    """`ui-contract.md` § 10: the fence a write raises gives focus back
    where the person left it -- a value typed and Tab land on the control
    Tab lands on with nothing written, the write's redraw and the editor's
    read-back after it notwithstanding (`task-setup.md` § 7a, § 9a).

    THE SILENT FAILURE: through 2.68.2 the person was left on the page's
    body, their next keystrokes going nowhere.  Never saved: the folder on
    disk stays as the fixture wrote it."""
    task_setup_on(page, app_at, filled_dir)
    box = page.locator(field).first
    box.wait_for(state="visible", timeout=20000)
    box.focus()
    page.keyboard.press("Tab")
    goes = _where_focus_is(page)
    assert goes, f"{what}: Tab with nothing written left the page's body"
    box.focus()
    box.fill(value)
    page.keyboard.press("Tab")
    page.wait_for_function("() => !window.molbuilder.pageBusy.isClaimed()",
                           timeout=30000)
    # ...AND AFTER THE READ-BACK'S PAUSE (400 ms), which once drew the stage
    # table again after the fence's release.
    page.wait_for_timeout(800)
    assert _where_focus_is(page) == goes, (
        f"{what}: a value typed and Tab left focus on "
        f"{_where_focus_is(page)!r}, not on {goes!r}")


def test_a_blank_run_row_says_the_queue_cards_value_as_it_changes(
        page, app_at, calc_dir):
    """`task-setup.md` § 6.2b, § 7a: a blank row says what the run uses --
    for a wall clock, the queue card's -- and a change on the queue card
    draws the run cards again.

    THE SILENT FAILURE: through 2.68.2 the queue card's write redrew
    nothing, and the row went on saying the old wall clock until another
    edit redrew the card.  Never saved."""
    task_setup_on(page, app_at, calc_dir)
    page.wait_for_selector(".ts-runcard .ts-row", timeout=20000)
    _add_a_run_setting(page, "time")
    page.wait_for_function(
        "() => !!document.querySelector('.ts-next-step:not([hidden]) "
        ".ts-runcard .ts-row[data-setting=\"time\"]')", timeout=20000)
    assert "0-04:00:00" in _rows(page)["time"]["placeholder"], _rows(page)
    committed(page, "#ts-ask-time", "0-05:00:00")
    page.wait_for_function("() => !window.molbuilder.pageBusy.isClaimed()",
                           timeout=30000)
    said = _rows(page)["time"]["placeholder"]
    assert "0-05:00:00" in said and "the queue card" in said, (
        f"the blank wall-clock row says {said!r} after the queue card "
        "changed to 0-05:00:00")


def test_a_check_that_cannot_run_SAYS_SO_rather_than_going_blank(
        page, app_at, filled_dir_put_back):
    """**"I don't know" is an answer; a blank space is not.**

    The fit panels used to set `hidden` on any failure, on the reasoning
    that the rows above are the substance and the card should not break.
    That produces the worst of the three readings: an empty space where a
    verdict belongs is indistinguishable from *everything fits* and from
    *this feature is gone*, and the one thing it never says is the true one
    — that the check could not run *(user, 2026-09-02: "we can't have a fit
    on. I just said, I don't know. Lack of information.")*.  Asked of the
    bench grid card's panel, `task-setup.md` § 6.2a: *"a failed fetch says
    the check could not run, with the server's reason"* -- whether a run
    fits is the preview's to say (§ 6.2b).

    Reached as a person reaches it: a folder on a machine that has no
    record -- nothing probed here -- so the server itself decides it cannot
    answer, and says why.
    """
    from molbuilder.scheduler import machine_scope_path
    filled_dir = filled_dir_put_back
    # NOTHING PROBED HERE.
    Path(machine_scope_path()).unlink()
    # A GRID TO CHECK: two points to measure, stated for this test -- the
    # fixture puts the request back after it.
    write_request(filled_dir, {**read_request(filled_dir),
                               "bench": {"mpi_np": [2, 4],
                                         "omp_threads": [1]}})
    with page.expect_response(
            lambda r: "/api/task-setup/bench-grid" in r.url,
            timeout=20000) as asked:
        task_setup_on(page, app_at, filled_dir)
    answer = asked.value.json()
    assert not answer.get("ok") and answer.get("error"), answer
    page.wait_for_function(
        "() => { const n = document.getElementById('ts-machine-fit');"
        " return n && !n.hidden && /Cannot say/.test(n.textContent); }",
        timeout=20000)
    said = page.evaluate(
        "() => document.getElementById('ts-machine-fit').textContent")
    assert "Cannot say whether this fits" in said, said
    # AND IT CARRIES THE SERVER'S REASON, not a paraphrase of our own --
    # drawn as a page draws the server's words.
    from support.pages import drawn
    assert drawn(answer["error"]) in said, (
        "the panel said it could not answer but not why: " + said)


# ---------------------------------------------------------------------------
#  What the card TELLS YOU TO RUN  (`task-setup.md` § 6.4, § 11)
# ---------------------------------------------------------------------------


def _two_stages(root):
    """A described calculation with TWO stages and a declared bench axis,
    on a workstation's record -- this machine's, where `jobset probe
    --write` puts it, written over the module's cluster.

    Two, because the claim under test is *per stage, not only the first* --
    the card once offered `prep bench` for `enabled[0]` alone, which a
    one-stage fixture cannot tell apart from correct.  A declared bench
    axis, because the Measure half names what a declaration varies
    (`viewer.js`: `benchVarying`) -- the half itself renders on every stage
    of a description `prep bench` takes (`if (!_fs.benchRefusal)`).
    """
    from conftest import write_machine_record
    from molbuilder.scheduler import Topology
    d = _described_h2(root, "ladder", coarse={"mesh_cutoff": 200},
                      tight={"mesh_cutoff": 400})
    # The axes to measure, declared once for the calculation -- which is
    # exactly why every enabled stage can be measured.
    req = read_request(d)
    req["bench"] = {"mpi_np": [1, 2], "omp_threads": [1]}
    # ...and the run's shape, stated -- a run states it or is refused.
    req["execution"] = {"mpi_np": 2, "omp_threads": 1}
    write_request(d, req)
    write_machine_record(
        scheduler=WORKSTATION, topology=Topology(sockets=2,
                                                 cores_per_socket=32))
    return d


@pytest.fixture()
def two_stage_dir(isolated_projects_root):
    """:func:`_two_stages`, under the test's own projects tree --
    `isolated_projects_root` points `$MOLBUILDER_PROJECTS` at it, and
    the files layer asks `projects_root()` at CALL time, so the live
    server serves it and the page opens a folder inside it."""
    return _two_stages(isolated_projects_root / "P2")


def test_the_commands_the_card_hands_over(page, app_at, two_stage_dir):
    """The commands a person copies, READ FROM THE PAGE: this reads what
    the card renders -- `task-setup.md` § 11: per member `prep bench
    <stage>` → `launch bench` → `summarize bench`, per group `prep task
    --group <N>`.

    The claims, all of them about what a person is TOLD:
      * every group's tab offers each member's benchmark and the group's
        own prep -- the card once hardwired `prep bench` to `enabled[0]`, a
        guess dressed as an answer;
      * each command names ITS OWN stage, or its own group;
      * the bench order is shown in order, because skipping `summarize` does
        not fail -- it quietly preps a run with no measured verdict behind it;
      * `launch` never carries `--target`, because launching happens ON the
        machine and there is nothing to target.
    """
    task_setup_on(page, app_at, two_stage_dir)
    # `state="attached"`: the stage blocks are TABS -- every stage renders
    # its own and all but the selected one carry `hidden`, so waiting for a
    # VISIBLE one would wait for the tab a person has not clicked.
    blocks = _commands_shown(page)
    joined = "\n".join(blocks)

    # ── every stage, not only the first; every group ───────────────────
    for stage in ("coarse", "tight"):
        assert f"prep bench {stage}" in joined, (
            f"the card offers no bench command for {stage!r} -- the axes are "
            "declared once for the calculation, so every enabled stage can "
            "be measured")
    for number in (1, 2):
        assert f"prep task --group {number}" in joined, (
            f"the card offers no prep of group {number}")

    # ── the order is load-bearing, and is shown ────────────────────────
    bench = next(b for b in blocks if "prep bench coarse" in b)
    assert (bench.index("prep bench") < bench.index("launch bench")
            < bench.index("summarize bench")), (
        "the bench order is not shown in order -- skipping summarize does "
        "not fail, it preps a run with no measured verdict behind it")

    # `launch` never carrying --target is asserted in
    # test_choosing_a_machine_puts_it_in_the_command_you_copy below,
    # which supplies the named record this test has no machine for.

    # ── and each half says what it is for, in the page's own component ──
    hints = page.eval_on_selector_all(
        "p.hint", "els => els.map(e => e.textContent).join('\\n')")
    assert "Measure a stage" in hints and "Run it" in hints, (
        "the group tabs do not explain themselves")
    # A person who filled the card and then wants something else for ONE prep
    # needs to know a flag wins -- otherwise the only visible path is editing
    # the job request again.
    # The flags named are `jobset prep task`'s own (`--omp` is not one).
    assert "--np / --cpus-per-task / --time" in hints, (
        "a person who filled the card is not told a flag still overrides it")


@pytest.fixture
def a_named_machine(two_stage_dir):
    """A second, NAMED machine beside "(this machine)", written where the
    server looks.

    The chain, all
    of it in this process because `support.live_server.serve()` runs the app
    on a THREAD -- so the env the test sets is the env the route reads:

        environments_dir()  ->  machine_scope_path().parent / "environments"
        machine_scope_path()->  $MOLBUILDER_CONFIG_DIR/environment.json
        known_machines()    ->  every *.json there, plus "(this machine)"

    `choice_required()` then answers True the moment ANY named record exists,
    so the page will not auto-select: a person has to click, which is exactly
    the interaction the claim is about.
    """
    from conftest import write_machine_record
    from molbuilder.scheduler import Topology
    write_machine_record(name="sol", scheduler=SLURM,
                         topology=Topology(sockets=2, cores_per_socket=64))
    return "sol"


def test_choosing_a_machine_puts_it_in_the_command_you_copy(
        page, app_at, two_stage_dir, a_named_machine):
    """Pick a remote machine; the prep commands gain `--target`, launch does not.

    `task-setup.md` § 6.4: *"They carry `--target` whenever the choice was
    required … and `launch` never carries it"*.  The defect this test found: `setMachine()` updated `_machine` and
    re-synced the prep BUTTONS, but never re-ran `renderNext()`, so the
    `pre.ts-cmd` blocks a person actually copies were built before the
    machine existed and kept a command with no `--target` in it.
    """
    from playwright.sync_api import expect
    task_setup_on(page, app_at, two_stage_dir)
    opt = machine(page, a_named_machine)
    opt.click()
    expect(opt).to_have_attribute("aria-pressed", "true", timeout=5000)

    blocks = _commands_shown(page)

    for words in ("prep bench coarse", "prep bench tight",
                  "prep task --group 1", "prep task --group 2"):
        line = next((l for b in blocks for l in b.splitlines()
                     if words in l), None)
        assert line, f"the card offers no `{words}` command"
        assert f"--target {a_named_machine}" in line, (
            f"a machine is chosen and the command a person copies is "
            f"{line.strip()!r} -- it preps for THIS machine while the "
            f"card says {a_named_machine!r}")

    for b in blocks:
        for line in b.splitlines():
            if "jobset launch" in line:
                assert "--target" not in line, (
                    f"launch carries a target: {line.strip()!r} -- launching "
                    f"happens ON the machine, so there is nothing to target")


def test_a_calculation_set_to_its_machine_is_shown_so(
        page, app_at, two_stage_dir, a_named_machine):
    """`task-setup.md` § 6.4, *a calculation already set to its machine is
    shown so*, the page's half: a calculation is set to the machine of its
    first prep, which does not change (`configuration.md` M-3), so once a
    stage is prepared the card shows that machine chosen, offers no other,
    and says why -- the folder's own answer, `set_to`.  The answer's half
    is `test_printed_commands_run.py`'s."""
    task_setup_on(page, app_at, two_stage_dir)
    this = machine(page)
    this.click()
    box = ".ts-task-prep"
    page.locator(f"{box} .ts-prep button:has-text('Preview task')") \
        .first.click()
    page.wait_for_function(
        "(sel) => Array.from(document.querySelectorAll(sel)).some("
        "b => /Prep task here/.test(b.textContent) && !b.disabled)",
        arg=f"{box} .ts-prep button", timeout=30000)
    page.locator(f"{box} .ts-prep button:has-text('Prep task here')") \
        .first.click()

    page.wait_for_selector("#ts-target-set:not([hidden])", timeout=60000)
    assert page.inner_text("#ts-target-set").startswith(
        "Set to (this machine)"), page.inner_text("#ts-target-set")
    assert this.get_attribute("aria-pressed") == "true"
    assert machine(page, a_named_machine).is_disabled(), (
        "a calculation set to this machine was offered another")


def test_the_notify_card_offers_this_machines_channels(
        page, app_at, two_stage_dir):
    """A channel configured on this machine appears as a tick you can see
    (`task-setup.md` § 9b: *"The list is painted from `GET
    /api/notify/channels`"*).

    Three steps that only run together in a browser: the card unhides once a
    description loads, `loadChannelNames()` asks the server, and the answer
    is painted as one label per channel.  Any of the three failing leaves a
    person unable to ask for a report that the machine is perfectly capable
    of sending -- and nothing else notices, because `job-request.json` is
    valid either way.

    WHY THE SECRET IS NOT CHECKED HERE.  It cannot reach this page: `_row` in
    `notify_setup.py` is the one door out and emits no `url` and no `key` at
    all -- `where` is already masked when it leaves the process.  A DOM scan
    for the key would pass on any painter whatsoever, which is a vacuous
    assertion wearing a security check's clothes; MEASURED, by adding
    `label.setAttribute("title", known.url)` to the painter and watching the
    scan stay green.  The claim is owned where it can fail:
    `test_notify_setup_api.py::test_a_webhook_address_is_masked_because_it_IS
    _the_credential` and `::test_every_address_is_masked_even_a_listeners`.
    """
    # THE CHANNEL CONFIGURED AS A PERSON CONFIGURES IT: through the route
    # the This machine page saves a channel by (`this-machine.md`), on the
    # server the page asks.
    saved = page.request.put(
        f"{app_at}/api/notify/channels/lab",
        data={"kind": "slack",
              "url": "https://hooks.example.invalid/services/T0/B0/XyZzY"})
    assert saved.ok, saved.text()

    task_setup_on(page, app_at, two_stage_dir)
    page.wait_for_function(
        "() => { const c = document.getElementById('ts-notify-card');"
        " return c && !c.hidden; }", timeout=20000)
    unfold(page, "ts-notify-card")     # the rail's: one card open at a time
    page.wait_for_selector("#ts-notify-channels input[type=checkbox]",
                           timeout=20000)

    ticks = page.eval_on_selector_all(
        "#ts-notify-channels label", "els => els.map(e => e.textContent)")
    assert any("lab" in t for t in ticks), (
        f"the machine has a channel called 'lab' and the card offers "
        f"{ticks!r} -- a tick a person cannot see is a report they cannot "
        f"ask for")


def test_the_reports_card_says_when_in_one_set_of_words(
        page, app_at, isolated_projects_root_module):
    """`task-setup.md` § 9b, `run-reports.md` § 2: the card's head and its
    note say when a run reports in the same words -- each SCF convergence,
    every N h.  THE FAILURE IT CATCHES: the head saying *each SCF
    converged* beside the note's *each SCF convergence*."""
    calc = _a_described_probe(isolated_projects_root_module / "prep_e2e_notify",
                              execution={"omp_threads": 1, "mpi_np": 2})
    req = read_request(calc)
    req["notify"] = {"on_scf_converged": True, "every_hours": 6,
                     "channels": ["*"], "report": ["*"]}
    write_request(calc, req)
    task_setup_on(page, app_at, calc)
    head = page.locator("#ts-notify-card-sum")
    page.wait_for_function(
        "() => (document.getElementById('ts-notify-card-sum') || {})"
        ".textContent", timeout=20000)
    assert head.text_content().startswith(
        "each SCF convergence \u00b7 every 6 h"), head.text_content()
    note = page.locator("#ts-notify-note").text_content()
    assert "each SCF convergence, every 6 h" in note, note


def test_a_queueless_machines_memory_is_said_in_the_servers_words(
        page, app_at, isolated_projects_root_module):
    """`quantities.mem_range`, the one memory speller: on a machine that
    states no queues, the queue note says its probed node's memory as the
    machine's summary does -- *125.6 GB*.  THE FAILURE IT CATCHES: the page
    rounding it its own way (*125 GB*, *1 TB*) beside the summary."""
    from conftest import write_machine_record
    from molbuilder.scheduler import Topology
    d = _a_described_probe(isolated_projects_root_module / "prep_nodemem")
    write_machine_record(topology=Topology(sockets=2, cores_per_socket=8,
                                           mem_total_gb=125.6))
    task_setup_on(page, app_at, d)
    picked_by_the_page(page)
    page.wait_for_function(
        "() => /probed node has/.test("
        "(document.getElementById('ts-ask-mem-note') || {}).textContent || '')",
        timeout=20000)
    note = page.text_content("#ts-ask-mem-note")
    assert "its probed node has 125.6 GB" in note, note


def test_a_bench_grid_answer_that_arrives_late_is_dropped(
        page, app_at, two_stage_dir):
    """`task-setup.md` § 6.2a, *a stale answer is dropped*: two edits, their
    replies out of order; the card keeps the LATER answer.

    Typing outruns the network.  An earlier reply landing after a later one
    would leave the card showing a grid for axes that no longer exist -- and
    it would look authoritative, because the panel says how many
    combinations fit.

    The claim is about ORDER, so this test controls the order, with the
    server's own answers: the first edit's reply is held back by the page's
    routing -- held, never made up: `route.continue_()` lets the real
    request through to the real route -- and let through only once the
    second's has painted.
    """
    task_setup_on(page, app_at, two_stage_dir)
    adder = '[aria-label="add a point to MPI ranks (np)"]'
    page.wait_for_selector(adder, timeout=20000)
    held = []

    def hold_the_first(route):
        # THE REQUESTS THIS TEST'S EDITS MAKE -- an axis of several points;
        # any other passes through, so the order held is the edits'.
        try:
            bench = json.loads(route.request.post_data or "{}").get(
                "bench") or {}
        except ValueError:
            bench = {}
        several = any(isinstance(v, list) and len(v) > 1
                      for v in bench.values())
        if several and not held:
            held.append(route)
        else:
            route.continue_()
    page.route("**/api/task-setup/bench-grid", hold_the_first)

    def add_a_point(value):
        """A point of the rank count added as a person adds one: ``value``
        typed into its row's box, and the box left."""
        committed(page, adder, value)

    def labels():
        return page.eval_on_selector_all(
            "#ts-machine-fit .ts-fit-label",
            "els => els.map(e => e.textContent)")

    add_a_point("111")
    # THE FIRST EDIT'S REQUEST, held.
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(100)
    assert held, "the first edit asked the server nothing"
    with page.expect_response(
            lambda r: "/api/task-setup/bench-grid" in r.url,
            timeout=20000) as second:
        add_a_point("222")
    want = [c["label"] for c in second.value.json()["cells"]]
    assert want, second.value.json()
    page.wait_for_function(
        "(want) => { const got = Array.from(document.querySelectorAll("
        "'#ts-machine-fit .ts-fit-label')).map(e => e.textContent);"
        " return JSON.stringify(got) === JSON.stringify(want); }",
        arg=want, timeout=20000)

    # NOW THE FIRST ANSWER ARRIVES -- another grid than the second's.
    with page.expect_response(
            lambda r: "/api/task-setup/bench-grid" in r.url,
            timeout=20000) as first:
        held[0].continue_()
    stale = [c["label"] for c in first.value.json()["cells"]]
    assert stale != want, (stale, want)
    # The page has it; its handler runs in the page's next turns.
    page.evaluate("() => new Promise(r => setTimeout(r, 300))")
    assert labels() == want, (
        f"a reply for the axes the user has already moved past repainted "
        f"the card: it shows {labels()!r}.  The grid now describes a bench "
        f"nobody asked for, and says how many combinations fit it")


def test_no_rung_is_taught_a_from_by_default(
        page, app_at, two_stage_dir):
    """By default the page composes no `--from`, even for a rung that
    continues (its `restart`, the default): which run a stage continues
    from is then its
    first launch's answer -- the newest run of the stage before it, which
    must have finished (`job-system.md` § 5.4; `task-setup.md` § 11,
    *Continue from*) -- and a `--from` is taken as said, so it appears only
    when a person chooses a run.

    MUTATION THIS MUST FAIL AGAINST: the page composing a `--from` again --
    here, the stage before the second prepared, its run opened.
    """
    from support.road import prep_groups
    prep_groups(two_stage_dir, stages=("coarse",))
    task_setup_on(page, app_at, two_stage_dir)
    cmds = _commands_shown(page)
    assert cmds, "the page taught no commands at all"
    assert not any("--from" in c for c in cmds), (
        "a rung whose card states nothing was taught a --from: "
        + repr([c for c in cmds if "--from" in c]))


#: A stage's name as a person might type one in Task setup -- letters,
#: digits and underscores, so one word the browser has no place to break
#: (`engines/stages.md` § 2: `[A-Za-z0-9_]+`, no length of ours) -- longer
#: than the card is wide, so the next-step list under the rows, which names
#: the stage too, has to break it as well.
_LONG_STAGE = ("relaxed_again_after_the_second_gold_layer_was_added_"
               "with_the_tighter_force_criterion_and_the_finer_mesh")


def test_a_long_stage_name_reads_whole_on_the_results_ladder(
        page, app_at, isolated_projects_root_module):
    """`web/results.md` § 2.4: a calculation's ladder on the Results tab
    shows each stage's name whole -- one a person typed in Task setup
    (added through its Save, `_described_h2`), longer than the card is
    wide, is broken inside its own cell and inside the next-step list's
    line, so nothing of the ladder lies past the card's edge at a
    1024-pixel window.

    THE SILENT FAILURE (the UI review, K2699-9): the one word widened the
    table past the card, which cut the name and the columns after it at the
    card's edge -- read only by a sideways scroll whose bar shows on
    hover."""
    d = _described_h2(isolated_projects_root_module / "prep_ladder",
                      "ladder", **{_LONG_STAGE: {"mesh_cutoff": 200}})
    page.set_viewport_size({"width": 1024, "height": 900})
    results_on(page, app_at, d)
    page.locator(".results-ladder-table").wait_for(state="visible",
                                                   timeout=20000)
    laid = page.evaluate(
        "(name) => { const host = document.getElementById('results-ladder');"
        " return {named: [...host.querySelectorAll('td')]"
        "                   .some(c => c.textContent === name),"
        "         past: host.scrollWidth - host.clientWidth}; }",
        _LONG_STAGE)
    assert laid["named"], f"no ladder row names {_LONG_STAGE}"
    assert laid["past"] <= 0, laid
